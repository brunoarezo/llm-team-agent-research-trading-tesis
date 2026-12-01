"""Lo que la mesa persiste además de lo que ya persiste `team_agent`.

La base es la misma (`init_db` de team_agent, esquema central intacto). Aquí
vive solo la tabla `mesa_sessions`, el estado para reanudar y el sidecar de
outcomes. No se toca `schema.sql` (decisions/0126).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path

from mesa.metricas import MetricasMesa

from team_agent.agents.researcher import signature
from team_agent.graph.session import StrategyOutcome
from team_agent.schemas.memory import ApprovedStrategy, VetoRecord
from team_agent.schemas.strategy import StrategyIdea

_SQL = """
CREATE TABLE IF NOT EXISTS mesa_sessions (
  session_id         TEXT PRIMARY KEY,   -- FK -> sessions.id
  team               TEXT NOT NULL,
  session_num        INTEGER NOT NULL,
  leader_session_id  TEXT,               -- la sesión del CLI, para --resume
  presupuesto        INTEGER,
  n_envios           INTEGER,
  n_revisiones       INTEGER,
  n_descartadas      INTEGER,            -- hipótesis descartadas antes del laboratorio
  termino            TEXT,               -- ok | timeout | max_turns | error
  transcript_file    TEXT,
  informe            TEXT,               -- JSON del InformeMesa, o NULL
  created_at         TEXT NOT NULL
);
"""
# Las columnas de las métricas v2 (decisions/0158). Salen de MetricasMesa para
# que un campo nuevo no pueda olvidarse aquí. Los dict van como JSON.
COLUMNAS_METRICAS: tuple[tuple[str, str], ...] = tuple(
    (f.name, "INTEGER" if f.type in ("int", int) else "TEXT") for f in fields(MetricasMesa))

_COLUMNAS_BASE = ("session_id", "team", "session_num", "leader_session_id", "presupuesto",
                  "n_envios", "n_revisiones", "n_descartadas", "termino", "transcript_file",
                  "informe", "created_at")
_lock = threading.Lock()


def asegurar_tabla(conn: sqlite3.Connection) -> None:
    """Crea `mesa_sessions` y le añade las columnas que le falten.

    Idempotente: la tabla del humo (12 columnas) gana las de las métricas y
    conserva sus filas. `mesa_sessions` no está en schema.sql, así que crecer
    aquí no dispara `SchemaDrift` en el esquema de team_agent."""
    conn.executescript(_SQL)
    existentes = {fila[1] for fila in conn.execute("PRAGMA table_info(mesa_sessions)")}
    for nombre, tipo in COLUMNAS_METRICAS:
        if nombre not in existentes:
            conn.execute(f"ALTER TABLE mesa_sessions ADD COLUMN {nombre} {tipo}")
    conn.commit()


def guardar_sesion_mesa(conn, session_id, team, session_num, leader_session_id, presupuesto,
                        n_envios, n_revisiones, n_descartadas, termino, transcript_file,
                        informe_json, metricas: MetricasMesa | None = None) -> None:
    """Por NOMBRE de columna: tras la migración la tabla tiene más columnas que
    las doce del humo y un INSERT posicional reventaría."""
    valores = dict(zip(_COLUMNAS_BASE, (
        session_id, team, session_num, leader_session_id, presupuesto, n_envios, n_revisiones,
        n_descartadas, termino, transcript_file, informe_json,
        datetime.now(timezone.utc).isoformat(timespec="seconds"))))
    if metricas is not None:
        for nombre, valor in asdict(metricas).items():
            valores[nombre] = (json.dumps(valor, ensure_ascii=False, sort_keys=True)
                               if isinstance(valor, dict) else valor)
    columnas = ", ".join(valores)
    marcas = ", ".join("?" * len(valores))
    conn.execute(f"INSERT OR REPLACE INTO mesa_sessions ({columnas}) VALUES ({marcas})",
                 tuple(valores.values()))
    conn.commit()


def ruta_transcript(experiment_dir, team: str, session_num: int) -> Path:
    return Path(experiment_dir) / "transcripts" / f"{team}_s{session_num:03d}.jsonl"


def ruta_estado(experiment_dir, team: str, session_num: int) -> Path:
    return Path(experiment_dir) / "estado" / f"{team}_s{session_num:03d}.json"


def guardar_estado(ruta: Path, estado: dict) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(estado, ensure_ascii=False, indent=2), encoding="utf-8")


def cargar_estado(ruta: Path) -> dict | None:
    if not ruta.exists():
        return None
    return json.loads(ruta.read_text(encoding="utf-8"))


def ruta_sidecar(experiment_dir, team: str, session_num: int) -> Path:
    return Path(experiment_dir) / "mesa" / f"{team}_s{session_num:03d}_outcomes.jsonl"


def ruta_registro(experiment_dir, team: str, session_num: int) -> Path:
    return Path(experiment_dir) / "mesa" / f"{team}_s{session_num:03d}_registro.jsonl"


def escribir_sidecar(experiment_dir, team: str, session_num: int, outcome, n: int,
                     iteracion_de: str | None = None) -> None:
    """Una línea por envío con el outcome ENTERO, no con un resumen.

    Es lo único que sobrevive a que el proceso se caiga a mitad de sesión: al
    reanudar (`mesa/sesion.py`) los outcomes del primer tramo se rehacen desde
    aquí, y solo así llegan a `anotar_en_memoria`, al aprendiz y a los totales
    de la memoria. Por eso viajan también `veto_record` y `approved_record`
    — el laboratorio ya los dejó en el outcome cuando se llama a esta función —
    y la firma de la idea, para que un reenvío en el segundo tramo se vea
    duplicado en vez de gastar otro envío.
    """
    ruta = ruta_sidecar(experiment_dir, team, session_num)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fila = {
        "n": n,
        "strategy_id": outcome.strategy_id,
        "approved": outcome.approved,
        "dropped_at": outcome.dropped_at,
        "reason": outcome.reason,
        "n_trades_is": outcome.n_trades_is,
        "n_trades_oos": outcome.n_trades_oos,
        "challenger_verdict": outcome.challenger_verdict,
        "challenger_verdict_r1": outcome.challenger_verdict_r1,
        "risk_manager_consulted": outcome.risk_manager_consulted,
        # Las cinco del tramo de ajuste (decisions/0144). Sin ellas, una sesión
        # reanudada perdería justo lo que el Forense y el Aprendiz necesitan.
        "sharpe_ajuste": outcome.sharpe_ajuste,
        "ancho_meseta": outcome.ancho_meseta,
        "parametros": outcome.parametros,
        "sharpe_ajuste_costes_x2": outcome.sharpe_ajuste_costes_x2,
        "ratio_coste_expectancy": outcome.ratio_coste_expectancy,
        "dsr_ajuste": outcome.dsr_ajuste,
        "idea": outcome.idea.model_dump(),
        "veto_record": outcome.veto_record.model_dump(mode="json") if outcome.veto_record else None,
        "approved_record": (outcome.approved_record.model_dump(mode="json")
                            if outcome.approved_record else None),
        "firma": signature(outcome.idea),
        # Qué envío itera este (None si es nuevo). Al reanudar se restaura en
        # `ctx.iteraciones`: sin esto, la tasa de iteración del primer tramo se perdería.
        "iteracion_de": iteracion_de,
    }
    with _lock, ruta.open("a", encoding="utf-8") as f:
        f.write(json.dumps(fila, ensure_ascii=False) + "\n")


def leer_sidecar(experiment_dir, team: str, session_num: int) -> list[dict]:
    ruta = ruta_sidecar(experiment_dir, team, session_num)
    if not ruta.exists():
        return []
    return [json.loads(linea) for linea in ruta.read_text(encoding="utf-8").splitlines()
            if linea.strip()]


def outcome_desde(fila: dict) -> StrategyOutcome:
    """El inverso de `escribir_sidecar`: rehace el `StrategyOutcome` entero."""
    veto = VetoRecord.model_validate(fila["veto_record"]) if fila.get("veto_record") else None
    aprobada = (ApprovedStrategy.model_validate(fila["approved_record"])
                if fila.get("approved_record") else None)
    return StrategyOutcome(
        idea=StrategyIdea(**fila["idea"]),
        strategy_id=fila["strategy_id"],
        approved=bool(fila.get("approved")),
        dropped_at=fila.get("dropped_at"),
        reason=fila.get("reason"),
        n_trades_is=int(fila.get("n_trades_is") or 0),
        n_trades_oos=int(fila.get("n_trades_oos") or 0),
        challenger_verdict=fila.get("challenger_verdict"),
        challenger_verdict_r1=fila.get("challenger_verdict_r1"),
        risk_manager_consulted=bool(fila.get("risk_manager_consulted")),
        approved_record=aprobada,
        veto_record=veto,
        # `.get` y no `[...]`: los sidecars de las sesiones de humo ya corridas
        # no llevan estas claves y una reanudación no puede reventar por eso.
        sharpe_ajuste=fila.get("sharpe_ajuste"),
        ancho_meseta=fila.get("ancho_meseta"),
        parametros=fila.get("parametros"),
        sharpe_ajuste_costes_x2=fila.get("sharpe_ajuste_costes_x2"),
        ratio_coste_expectancy=fila.get("ratio_coste_expectancy"),
        dsr_ajuste=fila.get("dsr_ajuste"),
    )


def escribir_registro(experiment_dir, team: str, session_num: int, registro: list[dict]) -> None:
    """El registro auditable de llamadas a herramientas, una por línea.

    Vive fuera de la base porque es traza, no dato del experimento: el cruce
    entre lo que el Líder declaró en su informe y lo que de verdad pidió a las
    herramientas se reconstruye con esto (decisions/0126).
    """
    ruta = ruta_registro(experiment_dir, team, session_num)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with _lock, ruta.open("a", encoding="utf-8") as f:
        for entrada in registro:
            f.write(json.dumps(entrada, ensure_ascii=False, default=str) + "\n")
