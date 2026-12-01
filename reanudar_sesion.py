"""Termina de procesar las ideas que quedaron PENDING en una sesión cortada.

POR QUÉ SE PUEDE
    El Researcher escribe cada idea en `ideas` **en cuanto la produce**, antes
    de procesarla (decisions/0047), así que una sesión que muere a mitad deja
    sus ideas enteras en la base con `status='PENDING'`. Lo que falta es
    escribirles el código y juzgarlas.

    `SessionStore` escribe incrementalmente por el mismo motivo declarado:
    "la diferencia entre poder reanudar y tener que volver a empezar".

POR QUÉ NO CONTAMINA
    El pipeline por idea --Coder, Optimizer, gates, Challenger, Evaluator,
    Risk Manager-- no lee la Team Memory para decidir. La única lectura es
    `memory_percentile` en el Evaluator, que desde decisions/0054 **no entra en
    el prompt**: se calcula y se guarda como variable medida. Así que procesar
    una idea ahora o hace tres horas da el mismo juicio, y el `config_sha` es
    el mismo.

    Lo que sí depende de la memoria es la *generación* de ideas, y esas ya
    están generadas: se reutilizan tal cual, sin volver a llamar al Researcher.

QUÉ NO HACE
    No vuelve a correr el Orchestrator ni el Researcher (sus salidas ya están),
    ni el mejorador ni el aprendiz (son de cierre de sesión y su ausencia queda
    registrada). Solo cierra las ideas que quedaron a medias, y recalcula los
    contadores de la fila de sesión contra lo que hay en la base.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

load_dotenv(".env")

from team_agent.config.preregistration import config_sha
from team_agent.data.provider import SplitProvider
from team_agent.graph.session import DROPPED_AT_ERROR, TeamClients, _process_idea
from team_agent.llm.client import LLMConfig, build_client
from team_agent.llm.contabilidad import repartir
from team_agent.logging_setup import setup_logging
from team_agent.persistence.db import connect
from team_agent.persistence.session_io import SessionStore
from team_agent.persistence.team_memory_io import load_team_memory, save_team_memory
from team_agent.schemas.strategy import StrategyIdea

ap = argparse.ArgumentParser()
ap.add_argument("sesion", type=int, help="numero de sesion a reanudar")
ap.add_argument("--experiment-dir", default="experiment-claude")
ap.add_argument("--equipo", default="claude-cli")
ap.add_argument("--model", default="claude-opus-5")
ap.add_argument("--coder-model", default="claude-sonnet-5")
ap.add_argument("--hilos", type=int, default=3)
ap.add_argument("--log", default="experiment-claude/logs/reanudar.log")
a = ap.parse_args()

setup_logging(log_file=a.log)
conn = connect(f"{a.experiment_dir}/experiment.db")
conn.row_factory = sqlite3.Row

pendientes = conn.execute(
    "SELECT id, payload FROM ideas WHERE team=? AND session_num=? AND status='PENDING'",
    (a.equipo, a.sesion),
).fetchall()
if not pendientes:
    raise SystemExit(f"la sesion {a.sesion} no tiene ideas PENDING")

print(f"sesion {a.sesion}: {len(pendientes)} ideas pendientes de juicio")

cfg = LLMConfig(max_tokens=32000, timeout_seconds=900)
llm = build_client("claude-cli", a.model, cfg)
coder_llm = build_client("claude-cli", a.coder_model, cfg)
por_rol, libro = repartir({
    "orchestrator": llm, "researcher": llm, "coder": coder_llm,
    "evaluator": llm, "challenger": llm, "risk_manager": llm,
    "mejorador": llm, "aprendiz": llm})
clientes = TeamClients(**por_rol)

datos = SplitProvider()
memoria = load_team_memory(a.equipo, a.experiment_dir)
store = SessionStore(conn, a.experiment_dir, a.equipo, a.sesion, config_sha())

lock = threading.Lock()
hechas = {"n": 0, "aprobadas": 0, "errores": 0}


def _una(par):
    i, fila = par
    crudo = json.loads(fila["payload"])
    idea = StrategyIdea(**{k: v for k, v in crudo.items() if not k.startswith("_")})
    t0 = time.time()
    try:
        outcome = _process_idea(idea, datos, clientes, memoria, a.sesion,
                               store=store, n=i, total=len(pendientes))
    except Exception as exc:  # noqa: BLE001 — igual que el runner: una no tumba al resto
        with lock:
            hechas["n"] += 1
            hechas["errores"] += 1
        print(f"  [{hechas['n']}/{len(pendientes)}] ERROR {type(exc).__name__}: "
              f"{str(exc)[:80]}", flush=True)
        return None

    with lock:
        hechas["n"] += 1
        if outcome.approved:
            hechas["aprobadas"] += 1
            if outcome.approved_record:
                memoria.active_strategies.append(outcome.approved_record)
        elif outcome.veto_record is not None:
            memoria.vetoed_strategies.append(outcome.veto_record)
        if outcome.dropped_at == DROPPED_AT_ERROR:
            hechas["errores"] += 1
        marca = "APROBADA" if outcome.approved else "vetada  "
        print(f"  [{hechas['n']}/{len(pendientes)}] {marca} {idea.name[:44]:46}"
              f" ({time.time() - t0:.0f}s)", flush=True)
    return outcome


with ThreadPoolExecutor(max_workers=a.hilos) as pool:
    list(pool.map(_una, enumerate(pendientes, 1)))

save_team_memory(memoria, a.experiment_dir)

# Los contadores de la fila se recalculan contra la base, que es la fuente de
# verdad: sumarlos en memoria daria el total de ESTA corrida y no el de la
# sesion entera, que incluye lo que se proceso antes del corte.
fila = conn.execute(
    """SELECT
         (SELECT count(*) FROM strategies WHERE session_num=? AND team=? AND status='ACTIVE') AS aprob,
         (SELECT count(*) FROM ideas WHERE session_num=? AND team=? AND status='PENDING') AS quedan
    """, (a.sesion, a.equipo, a.sesion, a.equipo)).fetchone()

print(f"\n{hechas['aprobadas']} aprobadas, {hechas['errores']} errores, "
      f"de {hechas['n']} procesadas")
print(f"sesion {a.sesion}: {fila['aprob']} aprobadas en total, "
      f"{fila['quedan']} ideas siguen pendientes")
print("\nAVISO: los contadores dropped_at_* de la fila de sesion NO se tocan aqui.")
print("Revisalos con el script de reconciliacion si hace falta.")
