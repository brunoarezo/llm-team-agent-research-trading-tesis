"""Runner de la mesa autónoma (decisions/0126). Correr desde la raíz:

    python -m mesa.run_mesa [--presupuesto 23] [--experiment-dir mesa/experiment-mesa]
                            [--memoria completa] [--debate una_pasada] [--stop ...] [--reanudar N]
                            [--sin-semilla]

Escribe SOLO bajo mesa/. El equipo rígido y sus bases no se tocan.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")

from mesa import config as C  # noqa: E402
from team_agent.config import settings  # noqa: E402
from team_agent.config.debate import (  # noqa: E402
    MODO_POR_DEFECTO as DEBATE_POR_DEFECTO, MODOS_EJECUTABLES as DEBATE_EJECUTABLES,
    validar as validar_debate)
from team_agent.config.memoria import (  # noqa: E402
    MODO_POR_DEFECTO as MEMORIA_POR_DEFECTO, MODOS_EJECUTABLES as MEMORIA_EJECUTABLES,
    validar as validar_memoria)
from team_agent.config.stops import (  # noqa: E402
    MODO_POR_DEFECTO as STOP_POR_DEFECTO, MODOS_EJECUTABLES as STOP_EJECUTABLES,
    validar as validar_stop)


def dentro_de_mesa(ruta: str) -> bool:
    raiz = (Path(__file__).resolve().parent)
    try:
        return Path(ruta).resolve().is_relative_to(raiz)
    except ValueError:
        return False


def estado_de_reanudacion(conn, team: str, n: int) -> str:
    """¿Se puede reanudar la sesión `n` de `team`? abierta | cerrada | inexistente.

    Reanudar una sesión ya cerrada la reabriría: el segundo tramo volvería a
    llamar a `cerrar_sesion` y a `guardar_sesion_mesa` sobre la misma fila,
    contando otra vez sus envíos y pisando su informe. Y sin fila en `sessions`
    no hay nada que reanudar — el `--reanudar` apuntaba a otro directorio.
    """
    fila = conn.execute("SELECT id, finished_at FROM sessions WHERE team=? AND session_num=?",
                        (team, n)).fetchone()
    if fila is None:
        return "inexistente"
    sesion_id, finished_at = fila[0], fila[1]
    if finished_at is not None:
        return "cerrada"
    ya = conn.execute("SELECT 1 FROM mesa_sessions WHERE session_id=?", (sesion_id,)).fetchone()
    return "cerrada" if ya else "abierta"


class SoloRolesNuevos:
    """Envoltorio del libro de costes que oculta los roles ya guardados.

    `guardar_costes` inserta una fila por rol sin mirar si ya está: llamándolo
    de nuevo al reanudar, cada rol del primer tramo quedaría duplicado y el
    coste por sesión saldría al doble. `guardar_costes` solo usa `por_rol()`,
    así que alcanza con filtrar ahí. Se prefiere perder los costes del segundo
    tramo (que el primero ya contó en parte) antes que inflar el total.
    """

    def __init__(self, libro, ya_guardados):
        self._libro, self._ya = libro, set(ya_guardados)

    def por_rol(self):
        return {r: g for r, g in self._libro.por_rol().items() if r not in self._ya}


def parsear(argv) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--presupuesto", type=int, default=C.PRESUPUESTO)
    ap.add_argument("--experiment-dir", default=C.DIRECTORIO_POR_DEFECTO)
    ap.add_argument("--memoria", default=MEMORIA_POR_DEFECTO, choices=list(MEMORIA_EJECUTABLES),
                    help="brazo del ablation de memoria (decisions/0078, 0148)")
    ap.add_argument("--debate", default=DEBATE_POR_DEFECTO, choices=list(DEBATE_EJECUTABLES))
    ap.add_argument("--stop", default=STOP_POR_DEFECTO, choices=list(STOP_EJECUTABLES))
    ap.add_argument("--reanudar", type=int, default=None, help="número de sesión cortada")
    ap.add_argument("--sin-semilla", action="store_true",
                    help="v2 sin la semilla del control (decisions/0151): permite correr una mesa "
                         "con memoria propia y sin semilla.json, y no siembra una vacía")
    ap.add_argument("--log", default=None)
    a = ap.parse_args(argv)
    if not dentro_de_mesa(a.experiment_dir):
        ap.error(f"--experiment-dir {a.experiment_dir} está fuera de mesa/: la mesa escribiría "
                 "fuera de su carpeta (decisions/0126)")
    return a


def semilla_de_la_sesion(modo: str, experiment_dir, sin_semilla: bool = False, **kw):
    """decisions/0151: en los brazos que ven el terreno, la mesa arranca con la
    memoria y el mapa del control en S0. Idempotente: si la mesa ya tiene
    memoria, no se toca. `kw` (base, memoria_base_dir) existe para los tests;
    por defecto son las rutas de `mesa.config`, relativas a la raíz del
    checkout principal.

    Todo lo que haría correr la sesión con un punto de partida distinto del
    declarado la detiene ANTES de abrirla:
    - una negativa de `sembrar` (control ya pasado de S0, S0 = 0, base o
      memoria del control ausentes) se propaga;
    - la base de una semilla registrada que no se puede leer es fatal;
    - en `v2`, una mesa con memoria propia y sin `semilla.json` se rechaza
      salvo `sin_semilla` (`--sin-semilla`), que además no siembra una mesa
      vacía. Una semilla ya registrada se usa igual.
    """
    from mesa.sembrar import leer_semilla, sembrar
    from mesa.sesion import _mapa_de_la_semilla
    from team_agent.config.memoria import ve_terreno
    from team_agent.persistence.team_memory_io import memory_path

    if not ve_terreno(modo):
        return None
    if sin_semilla:
        semilla = leer_semilla(experiment_dir)
    else:
        con_memoria = memory_path(C.EQUIPO, experiment_dir).exists()
        semilla = sembrar(experiment_dir, **kw)
        if semilla is None and con_memoria and modo == "v2":
            raise RuntimeError(
                f"{experiment_dir} ya tiene memoria propia de la mesa y no tiene semilla.json: "
                "no arrancó igual que el control (decisions/0151). Para correr v2 igual, pasar "
                "--sin-semilla")
    if semilla is None:
        print("aviso: la mesa corre sin semilla del control; "
              "el mapa de terreno será solo el de la mesa")
        return None
    # Fatal antes de abrir la sesión, no a mitad de ella.
    _mapa_de_la_semilla(semilla, "a abrir")
    return semilla


# Código de salida cuando la semilla del control no se puede usar (negativa de
# `sembrar`, base ilegible, v2 con memoria propia y sin semilla.json): ninguna
# sesión se abrió, y `correr_mesa.sh` lo distingue de una cuota agotada.
SALIDA_SEMILLA = 3


def config_del_lider(presupuesto: int):
    """La configuración del Líder para un presupuesto: turnos y reloj escalan
    con él (decisions/0158). `mcp_url` lo completa la sesión al levantar el servidor."""
    from mesa.agentes import SYSTEM_LIDER, agentes_json
    from mesa.driver import ConfigLider
    from mesa.informe import JSON_SCHEMA
    return ConfigLider(modelo=C.MODELO_LIDER, mcp_url="", agentes_json=agentes_json(),
                       system_prompt=SYSTEM_LIDER, json_schema=JSON_SCHEMA,
                       max_turnos=C.max_turnos(presupuesto), timeout_s=C.timeout_s(presupuesto))


def main(argv=None) -> int:
    a = parsear(argv if argv is not None else sys.argv[1:])
    from mesa.persistencia import (asegurar_tabla, cargar_estado, guardar_sesion_mesa,
                                   ruta_estado, ruta_transcript)
    from mesa.sesion import run_session_mesa
    from team_agent.config.preregistration import config_sha
    from team_agent.config.settings import DATA_SOURCE
    from team_agent.data.provider import SplitProvider
    from team_agent.graph.session import TeamClients
    from team_agent.llm.client import LLMConfig, build_client
    from team_agent.llm.contabilidad import repartir
    from team_agent.logging_setup import setup_logging
    from team_agent.persistence.db import init_db
    from team_agent.persistence.session_io import (
        SessionStore, abrir_sesion, cerrar_sesion, guardar_costes, siguiente_sesion)
    from team_agent.persistence.team_memory_io import load_team_memory, save_team_memory

    modo = validar_memoria(a.memoria)
    modo_debate = validar_debate(a.debate)
    modo_stop = validar_stop(a.stop)
    settings.DEBATE_MODE = modo_debate
    settings.STOP_MODE = modo_stop
    setup_logging(log_file=a.log or f"{a.experiment_dir}/logs/mesa.log")

    # Antes de todo lo demás, y antes de cargar la memoria: sembrar puede
    # crearla (decisions/0151), y una negativa no debe abrir ninguna sesión.
    try:
        semilla = semilla_de_la_sesion(modo, a.experiment_dir, sin_semilla=a.sin_semilla)
    except (RuntimeError, OSError) as exc:
        print(f"SEMILLA RECHAZADA ({type(exc).__name__}): {exc}")
        return SALIDA_SEMILLA

    datos = SplitProvider()
    cfg_llm = LLMConfig(max_tokens=32000, timeout_seconds=900)
    juicio = build_client("claude-cli", C.MODELO_JUICIO, cfg_llm)
    coder = build_client("claude-cli", C.MODELO_CODER, cfg_llm)
    # Sin mejorador: la mesa itera por el Forense, no por la segunda oleada.
    por_rol, libro = repartir({
        "orchestrator": juicio, "researcher": juicio, "coder": coder, "evaluator": juicio,
        "challenger": juicio, "risk_manager": juicio, "aprendiz": juicio})
    clientes = TeamClients(**por_rol)

    memoria = load_team_memory(C.EQUIPO, a.experiment_dir)
    conn = init_db(f"{a.experiment_dir}/experiment.db")
    asegurar_tabla(conn)

    reanudar, roles_ya_guardados = None, set()
    if a.reanudar:
        n_sesion = a.reanudar
        estado_sesion = estado_de_reanudacion(conn, C.EQUIPO, n_sesion)
        if estado_sesion == "inexistente":
            print(f"no hay sesión {n_sesion} de {C.EQUIPO} en {a.experiment_dir}/experiment.db; "
                  "nada que reanudar")
            return 2
        if estado_sesion == "cerrada":
            print(f"la sesión {n_sesion} ya cerró; no se reanuda")
            return 2
        reanudar = cargar_estado(ruta_estado(a.experiment_dir, C.EQUIPO, n_sesion))
        if not reanudar:
            print(f"no hay estado guardado para la sesión {n_sesion}")
            return 2
        sesion_id = conn.execute("SELECT id FROM sessions WHERE team=? AND session_num=?",
                                 (C.EQUIPO, n_sesion)).fetchone()[0]
        roles_ya_guardados = {r for (r,) in conn.execute(
            "SELECT role FROM session_costs WHERE session_id=?", (sesion_id,))}
    else:
        n_sesion = siguiente_sesion(conn, C.EQUIPO)
        MODELOS = {r: C.MODELO_JUICIO for r in ("orchestrator", "researcher", "evaluator", "challenger",
                                                  "risk_manager", "aprendiz")}
        MODELOS["coder"] = C.MODELO_CODER
        for r in ("lider", "investigador", "esceptico_estadistico", "esceptico_operativo", "forense"):
            MODELOS[r] = C.MODELO_LIDER
        sesion_id = abrir_sesion(conn, C.EQUIPO, n_sesion, config_sha(), MODELOS, a.presupuesto,
                                 DATA_SOURCE, memory_mode=modo, debate_mode=modo_debate)
    store = SessionStore(conn, a.experiment_dir, C.EQUIPO, n_sesion, config_sha())
    cfg = config_del_lider(a.presupuesto)
    print(f"MESA sesión {n_sesion} de {C.EQUIPO} -> {a.experiment_dir}/ | presupuesto {a.presupuesto}")

    t0 = time.time()
    r = run_session_mesa(C.EQUIPO, n_sesion, memoria, clientes, datos, presupuesto=a.presupuesto,
                         cfg_lider=cfg, experiment_dir=a.experiment_dir, store=store,
                         modo_memoria=modo, modo_debate=modo_debate, modo_stop=modo_stop,
                         reanudar=reanudar, semilla=semilla)
    save_team_memory(memoria, a.experiment_dir)
    libro.anotar("lider", r.lider.usage.get("input_tokens", 0), r.lider.usage.get("output_tokens", 0),
                 time.time() - t0, 0)
    modelos = json.loads(conn.execute("SELECT models FROM sessions WHERE id=?", (sesion_id,)).fetchone()[0])
    guardar_costes(conn, sesion_id, C.EQUIPO, n_sesion,
                   SoloRolesNuevos(libro, roles_ya_guardados), modelos)
    cerrar_sesion(conn, sesion_id, r.session, time.time() - t0, usage={
        "input_tokens": juicio.usage.input_tokens + coder.usage.input_tokens + r.lider.usage.get("input_tokens", 0),
        "output_tokens": juicio.usage.output_tokens + coder.usage.output_tokens + r.lider.usage.get("output_tokens", 0),
        "calls": juicio.usage.calls + coder.usage.calls + 1})
    guardar_sesion_mesa(conn, sesion_id, C.EQUIPO, n_sesion, r.leader_session_id, a.presupuesto,
                        r.n_envios, r.n_revisiones, r.n_descartadas, r.lider.termino,
                        ruta_transcript(a.experiment_dir, C.EQUIPO, n_sesion)
                        .relative_to(a.experiment_dir).as_posix(),
                        r.informe.model_dump_json() if r.informe else None,
                        metricas=r.metricas)
    print(f"\n{r.n_envios} envíos | {len(r.session.approved)} aprobadas | término {r.lider.termino} | "
          f"{(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
