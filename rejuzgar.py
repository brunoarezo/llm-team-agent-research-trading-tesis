"""Re-juzga estrategias a las que un defecto nuestro les negó el juicio.

POR QUÉ EXISTE
    El DSR deflactaba el tramo equivocado (decisions/0052) y vetaba en los
    gates. Los gates deciden **sin consultar al modelo**, así que las que caían
    ahí nunca llegaban al Risk Manager. No es que se las rechazara: es que
    nadie las juzgó.

QUÉ CONSERVA, Y POR QUÉ IMPORTA
    Reutiliza el `strategy_id` original, del que sale la semilla del
    optimizador. Con un id nuevo saldrían otros parámetros y sería otra
    estrategia. Así lo único que cambia es el DSR corregido y lo que viene
    después de él.

    Reutiliza también el código guardado: el Coder no vuelve a escribir nada.

QUÉ NO PUEDE CONSERVAR
    El texto de la idea, si la sesión es anterior a la 9 —cuando empezó a
    guardarse—. Sin él, el Challenger y el Risk Manager juzgan un texto
    reconstruido y su dictamen no es el que habrían dado. Esas se marcan.

RE-JUICIO MASIVO
    `--todas` re-juzga todo lo re-juzgable de un experimento. Existe porque el
    registro es heterogéneo: cada estrategia se juzgó con el sistema que había
    ese día, y decisions/0052, 0062 y 0063 dicen las tres que "el embudo previo
    no describe el sistema corregido". Pasarlas todas por el criterio actual lo
    vuelve homogéneo (decisions/0067).

    Se saltan las que murieron en el Coder: su código no compila, así que no
    hay nada que re-juzgar.
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

load_dotenv(".env")

from team_agent.data.provider import SplitProvider
from team_agent.graph.session import TeamClients, _process_idea
from team_agent.llm.client import LLMConfig, build_client
from team_agent.llm.contabilidad import repartir
from team_agent.logging_setup import setup_logging
from team_agent.persistence.db import connect
from team_agent.persistence.session_io import SessionStore
from team_agent.persistence.team_memory_io import load_team_memory, save_team_memory
from team_agent.config.preregistration import config_sha
from team_agent.schemas.strategy import StrategyIdea

ap = argparse.ArgumentParser()
ap.add_argument("ids", nargs="*", help="strategy_id de las estrategias a re-juzgar")
ap.add_argument("--todas", action="store_true",
                help="re-juzga todo lo re-juzgable del experimento")
ap.add_argument("--hilos", type=int, default=3,
                help="cuantas a la vez; el CLI falla si se le aprieta mucho")
ap.add_argument("--provider", default="kimi")
ap.add_argument("--model", default="kimi-k3")
ap.add_argument("--experiment-dir", default="experiment")
ap.add_argument("--log", default="experiment/logs/rejuicio.log")
ap.add_argument("--idea-json", default=None,
                help="idea reconstruida, para estrategias anteriores a la sesion 9, "
                     "cuando el Researcher todavia no guardaba su texto")
a = ap.parse_args()

setup_logging(log_file=a.log)
conn = connect(f"{a.experiment_dir}/experiment.db")

llm = build_client(a.provider, a.model, LLMConfig(max_tokens=32000, timeout_seconds=900))
por_rol, libro = repartir({r: llm for r in (
    "orchestrator", "researcher", "coder", "evaluator", "challenger",
    "risk_manager", "mejorador")})
clientes = TeamClients(**por_rol)
datos = SplitProvider()
memoria = load_team_memory(a.provider, a.experiment_dir)
print(f"memoria: {len(memoria.active_strategies)} aprobadas, "
      f"{len(memoria.vetoed_strategies)} vetadas")

if a.todas:
    a.ids = [r[0] for r in conn.execute(
        "SELECT id FROM strategies WHERE code_file IS NOT NULL "
        "AND code_file NOT LIKE '%INVALIDO%' ORDER BY session_num, id")]
    print(f"re-juicio masivo: {len(a.ids)} estrategias, {a.hilos} a la vez")

lock = threading.Lock()
hechas = {"n": 0, "aprobadas": 0}


def _una(sid):
    with lock:
        fila = conn.execute(
            "SELECT s.name, s.session_num, s.code_file, i.payload FROM strategies s "
            "LEFT JOIN ideas i ON i.strategy_id = s.id WHERE s.id = ?", (sid,)).fetchone()
    if fila is None:
        print(f"  no existe la estrategia {sid}")
        return
    nombre, n_sesion, code_file, payload = fila

    if not payload and not a.idea_json:
        mensaje = (f"{sid}: sin la idea original guardada. Re-juzgarla obligaria a "
                   f"reconstruir su tesis, y el Challenger juzgaria ese texto "
                   f"inventado en vez del del Researcher.")
        if a.todas:
            print(f"  SALTADA {mensaje}")
            return
        sys.exit(mensaje + " Pasa --idea-json solo si asumes eso explicitamente.")

    if payload:
        crudo = json.loads(payload)
    else:
        # El dictamen que salga juzga un texto reconstruido, no el del
        # Researcher. Queda dicho aqui, en el JSON y en decisions/0055.
        print(f"  AVISO: idea reconstruida desde {a.idea_json}")
        with open(a.idea_json, encoding="utf-8") as f:
            crudo = json.load(f)
    idea = StrategyIdea(**{k: v for k, v in crudo.items() if not k.startswith("_")})
    codigo = (f"{a.experiment_dir}/{code_file}").replace("\\", "/")
    with open(codigo, encoding="utf-8") as f:
        fuente = f.read()

    print(f"\n{'='*70}\n{nombre[:66]}\n  id {sid}  |  sesion {n_sesion}\n{'='*70}")

    # Las filas del juicio anterior se retiran para que no queden dos informes
    # por estrategia y los recuentos salgan al doble. Lo que se pierde aquí
    # está conservado donde tiene que estarlo: el DSR viejo en
    # experiment/dsr_variantes.csv y el porqué en decisions/0052 y 0055.
    with lock:
        for tabla in ("validation_reports", "backtest_results"):
            conn.execute(f"DELETE FROM {tabla} WHERE strategy_id = ?", (sid,))
        conn.commit()

    store = SessionStore(conn, a.experiment_dir, a.provider, n_sesion, config_sha())
    t0 = time.time()
    outcome = _process_idea(
        idea, datos, clientes, memoria, n_sesion, store=store,
        codigo_existente=fuente, strategy_id_fijo=sid)

    with lock:
        hechas["n"] += 1
        if outcome.approved:
            hechas["aprobadas"] += 1
            if outcome.approved_record:
                memoria.active_strategies.append(outcome.approved_record)
        marca = "APROBADA" if outcome.approved else "vetada"
        cola = "" if outcome.approved else f": {(outcome.reason or '')[:70]}"
        print(f"  [{hechas['n']}/{len(a.ids)}] {marca:9s} {nombre[:40]:42s}"
              f" ({time.time() - t0:.0f}s){cola}", flush=True)


with ThreadPoolExecutor(max_workers=a.hilos) as pool:
    list(pool.map(_una, a.ids))


def reconciliar(memoria, conn):
    """Deja la memoria diciendo lo mismo que la base.

    Re-juzgar solo anadia: una estrategia aprobada antes y vetada ahora seguia
    figurando como activa, y una aprobada dos veces aparecia duplicada. La base
    es la fuente de verdad —`save_strategy` la reemplaza con el estado nuevo—
    asi que la memoria se recorta contra ella (decisions/0067).
    """
    activas = {r[0] for r in conn.execute(
        "SELECT id FROM strategies WHERE status = 'ACTIVE'")}
    vistas, salida = set(), []
    for s in memoria.active_strategies:
        if s.id in activas and s.id not in vistas:
            vistas.add(s.id)
            salida.append(s)
    retiradas = len(memoria.active_strategies) - len(salida)
    memoria.active_strategies = salida
    memoria.total_approved = len(salida)
    if retiradas:
        print(f"memoria reconciliada: {retiradas} entrada(s) retirada(s) "
              f"(vetadas al re-juzgar o duplicadas)")
    return memoria


memoria = reconciliar(memoria, conn)
save_team_memory(memoria, a.experiment_dir)
print(f"\n{hechas['aprobadas']} aprobadas de {hechas['n']} re-juzgadas")
print(f"memoria: {len(memoria.active_strategies)} aprobadas")
