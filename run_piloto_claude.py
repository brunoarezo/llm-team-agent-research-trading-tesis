"""Piloto de Team Claude, servido por el CLI en vez de por la API.

QUÉ RESPONDE
    Si Claude propone ideas con más ventaja que Kimi. Tres sesiones seguidas
    dieron 0 aprobadas de 66 ideas con los defectos de evaluación ya
    corregidos, así que la pregunta abierta es si el cuello de botella es el
    modelo o el diseño de la tarea.

QUÉ **NO** ES
    Un resultado de la tesis. El CLI no expone temperatura ni `max_tokens`, y
    decisions/0004 exige que ambos sean idénticos entre equipos, así que lo que
    salga de aquí no es atribuible al modelo: es un tanteo (decisions/0057).

    Por eso escribe en su propio directorio de experimento y con equipo
    `claude-cli`, para no mezclarse con las sesiones de Kimi ni contaminar la
    base del experimento.
"""
import argparse
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")

from team_agent.config import settings
from team_agent.config.debate import (
    MODO_POR_DEFECTO as DEBATE_POR_DEFECTO,
    MODOS_EJECUTABLES as DEBATE_EJECUTABLES,
    validar as validar_debate)
from team_agent.config.memoria import (
    MODO_POR_DEFECTO, MODOS_EJECUTABLES, validar as validar_memoria)
from team_agent.config.preregistration import config_sha
from team_agent.config.settings import DATA_SOURCE
from team_agent.config.stops import (
    MODO_POR_DEFECTO as STOP_POR_DEFECTO,
    MODOS_EJECUTABLES as STOP_EJECUTABLES,
    validar as validar_stop)
from team_agent.data.provider import SplitProvider
from team_agent.graph.session import TeamClients, run_session
from team_agent.llm.client import LLMConfig, build_client
from team_agent.llm.contabilidad import repartir
from team_agent.logging_setup import setup_logging
from team_agent.persistence.db import init_db
from team_agent.persistence.session_io import (
    SessionStore, abrir_sesion, anotar_asignador, cerrar_sesion, guardar_costes,
    siguiente_sesion)
from team_agent.persistence.team_memory_io import load_team_memory, save_team_memory

ap = argparse.ArgumentParser()
ap.add_argument("--ideas", type=int, default=20)
ap.add_argument("--model", default="claude-opus-5", help="modelo de los roles de juicio")
ap.add_argument("--coder-model", default="claude-sonnet-5",
                help="modelo del Coder; la gama rápida, igual que en decisions/0034")
ap.add_argument("--log", default="experiment-claude/logs/piloto.log")
# Directorio propio: el piloto NO entra en la base del experimento.
ap.add_argument("--experiment-dir", default="experiment-claude")
# El brazo del ablation de memoria (decisions/0078, 0148). Va al argumento y a
# la base: una corrida sin memoria, o con el mapa de terreno, tiene que ser
# distinguible después.
ap.add_argument("--memoria", default=MODO_POR_DEFECTO, choices=list(MODOS_EJECUTABLES),
                help="brazo del ablation: qué mitades de la memoria ve el equipo "
                     "(v2 añade el mapa de terreno y descongela las reglas)")
# El brazo de debate arbitrado (decisions/0095). Va al argumento y a la base:
# una corrida con debate arbitrado tiene que ser distinguible después.
ap.add_argument("--debate", default=DEBATE_POR_DEFECTO,
                choices=list(DEBATE_EJECUTABLES),
                help="brazo de debate del trio de evaluacion (decisions/0095)")
# El brazo de stop loss declarado (decisions/0117). Va al argumento y a la
# base: una corrida con stop tiene que ser distinguible después.
ap.add_argument("--stop", default=STOP_POR_DEFECTO, choices=list(STOP_EJECUTABLES),
                help="brazo de stop loss (decisions/0117)")
# El brazo A2 de H3 (decisions/0185): un asignador de Thompson sampling decide la
# celda de cada idea. Va al argumento y a la base (`sessions.asignador`).
ap.add_argument("--asignador", default="ninguno", choices=["ninguno", "thompson"],
                help="quién decide la celda de cada idea (H3, decisions/0185)")
a = ap.parse_args()
modo = validar_memoria(a.memoria)
modo_debate = validar_debate(a.debate)
modo_stop = validar_stop(a.stop)
settings.DEBATE_MODE = modo_debate   # para que entre en el config_sha
settings.STOP_MODE = modo_stop   # para que entre en el config_sha


def _misma_ruta(a: str, b: str) -> bool:
    """Compara dos rutas por su forma resuelta (absoluta, sin `.`/`..`/barra
    final), no por igualdad de string. Comparar por texto deja pasar
    'experiment-claude/' o './experiment-claude' -que son la misma carpeta
    en disco- porque no son iguales como cadena al valor por defecto
    'experiment-claude'. Con 109 sesiones con datos y 105 estrategias aprobadas
    irrecuperables en esa carpeta, la guardia tiene que reconocer la carpeta,
    no el texto exacto que alguien tipeó."""
    return Path(a).resolve() == Path(b).resolve()


# Un brazo de ablation NO escribe en la fábrica. Sus sesiones dejan vetos y
# aprobadas en la Team Memory del equipo, y esas ideas las propuso un equipo que
# no veía la memoria: no son datos falsos, son de otra condición experimental, y
# mezclarlas rompe la serie de aprendizaje (decisions/0093).
# Excepción: `v2` SÍ escribe en la fábrica. No es un ablation que se compara
# contra la serie — es la continuación de `completa` con el mapa de terreno
# encima (decisions/0148), así que sus sesiones son del mismo linaje. El resto
# de los brazos —incluido `solo_terreno`, que está implementado pero es un
# ablation— siguen rechazados en la carpeta de la fábrica.
_MEMORIA_PERMITIDA_EN_FABRICA = (MODO_POR_DEFECTO, "v2")
if (modo not in _MEMORIA_PERMITIDA_EN_FABRICA
        and _misma_ruta(a.experiment_dir, ap.get_default("experiment_dir"))):
    ap.error(
        f"--memoria {modo} escribiría en la fábrica ({a.experiment_dir}). "
        "Un brazo de ablation va a su propio directorio, p. ej. "
        f"--experiment-dir experiment-ablation (permitidos en la fábrica: "
        f"{_MEMORIA_PERMITIDA_EN_FABRICA})")

# Mismo guardia para el brazo de debate, y por el mismo motivo: `arbitrado`
# cambia qué estrategias se aprueban —es la razón declarada por la que
# `debate_mode` entra en el `config_sha`— y sus vetos y aprobadas caen en el
# mismo `save_team_memory` que alimenta la sesión siguiente. La norma que dejó
# decisions/0093 es general: una condición experimental nueva estrena
# directorio.
if (modo_debate != DEBATE_POR_DEFECTO
        and _misma_ruta(a.experiment_dir, ap.get_default("experiment_dir"))):
    ap.error(
        f"--debate {modo_debate} escribiría en la fábrica ({a.experiment_dir}). "
        "Un brazo de ablation va a su propio directorio, p. ej. "
        "--experiment-dir experiment-debate")

# Misma guardia que los otros dos brazos: una condición experimental nueva
# estrena directorio. El brazo de stop cambia qué estrategias se aprueban, y
# sus vetos y aprobadas caen en el mismo save_team_memory que alimenta la
# sesión siguiente (decisions/0093, 0097).
if (modo_stop != STOP_POR_DEFECTO
        and _misma_ruta(a.experiment_dir, ap.get_default("experiment_dir"))):
    ap.error(
        f"--stop {modo_stop} escribiría en la fábrica ({a.experiment_dir}). "
        "Un brazo va a su propio directorio, p. ej. "
        "--experiment-dir experiment-stop")

# El asignador lee el mapa de terreno, que solo existe con memoria v2; y es una
# condición experimental nueva, así que estrena directorio (decisions/0093, 0185).
if a.asignador != "ninguno":
    if modo != "v2":
        ap.error(f"--asignador {a.asignador} necesita --memoria v2 (lee el mapa de terreno)")
    if _misma_ruta(a.experiment_dir, ap.get_default("experiment_dir")):
        ap.error(f"--asignador {a.asignador} escribiría en la fábrica ({a.experiment_dir}). "
                 "Un brazo va a su propio directorio, p. ej. --experiment-dir experiment-h3-a2")

setup_logging(log_file=a.log)

datos = SplitProvider()
# `timeout` es lo único de LLMConfig que el CLI respeta. Se deja explícito para
# que se vea que temperatura y max_tokens NO se están fijando (decisions/0057).
cfg = LLMConfig(max_tokens=32000, timeout_seconds=900)
llm = build_client("claude-cli", a.model, cfg)
coder_llm = build_client("claude-cli", a.coder_model, cfg) if a.coder_model else llm

por_rol, libro = repartir({
    "orchestrator": llm, "researcher": llm, "coder": coder_llm,
    "evaluator": llm, "challenger": llm, "risk_manager": llm,
    "mejorador": llm, "aprendiz": llm})
clientes = TeamClients(**por_rol)
print(f"PILOTO (no es el experimento) — roles de juicio: {a.model} | coder: {a.coder_model}")

EQUIPO = "claude-cli"
memoria = load_team_memory(EQUIPO, a.experiment_dir)
print(f"memoria: {memoria.total_sessions} sesiones previas, "
      f"{len(memoria.active_strategies)} aprobadas")

conn = init_db(f"{a.experiment_dir}/experiment.db")
n_sesion = siguiente_sesion(conn, EQUIPO)
MODELOS = {r: a.model for r in (
    "orchestrator", "researcher", "evaluator", "challenger", "risk_manager",
    "mejorador", "aprendiz")}
MODELOS["coder"] = a.coder_model or a.model
sesion_id = abrir_sesion(conn, EQUIPO, n_sesion, config_sha(), MODELOS,
                        a.ideas, DATA_SOURCE, memory_mode=modo,
                        debate_mode=modo_debate, asignador=a.asignador)
store = SessionStore(conn, a.experiment_dir, EQUIPO, n_sesion, config_sha())
print(f"sesion {n_sesion} del piloto {EQUIPO} -> {a.experiment_dir}/")

t0 = time.time()
r = run_session(EQUIPO, n_sesion, memoria, clientes, datos, n_ideas=a.ideas,
                store=store, modo_memoria=modo, modo_debate=modo_debate,
                modo_stop=modo_stop, asignador=a.asignador)
if a.asignador != "ninguno":
    anotar_asignador(conn, sesion_id, r.celdas_asignadas, r.fuera_de_celda,
                     r.celdas_sin_cubrir)
print(f"\ninstrumentos usados: {datos.cargados()}")

save_team_memory(memoria, a.experiment_dir)
guardar_costes(conn, sesion_id, EQUIPO, n_sesion, libro, MODELOS)
cerrar_sesion(conn, sesion_id, r, time.time() - t0, usage={
    "input_tokens": llm.usage.input_tokens + (coder_llm.usage.input_tokens if coder_llm is not llm else 0),
    "output_tokens": llm.usage.output_tokens + (coder_llm.usage.output_tokens if coder_llm is not llm else 0),
    "calls": llm.usage.calls + (coder_llm.usage.calls if coder_llm is not llm else 0),
})

gasto, tot = libro.por_rol(), libro.total()
print(f"\n{'rol':14s} {'modelo':22s} {'llam':>5s} {'fallos':>7s} {'tok out':>10s} {'min':>7s}")
print("-" * 72)
for rol, g in sorted(gasto.items(), key=lambda kv: -kv[1].output_tokens):
    print(f"{rol:14s} {MODELOS.get(rol, '?')[:22]:22s} {g.calls:5d} {g.failures:7d} "
          f"{g.output_tokens:10,d} {g.seconds / 60:7.1f}")
print("-" * 72)
print(f"{'TOTAL':14s} {'':22s} {tot.calls:5d} {tot.failures:7d} "
      f"{tot.output_tokens:10,d} {tot.seconds / 60:7.1f}")
print(f"\nreloj: {(time.time() - t0) / 60:.1f} min")
