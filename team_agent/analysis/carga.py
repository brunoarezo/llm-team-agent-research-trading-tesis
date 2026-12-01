"""Lectura de una estrategia persistida, para análisis y notebooks.

Recompone en un solo objeto lo que la sesión dejó repartido entre
`experiment.db` (metadata, métricas, informe de validación) y los parquet
(retornos y operaciones por tramo).
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from team_agent.persistence.db import connect


@dataclass
class Tramo:
    """Un tramo de backtest: dentro o fuera de muestra."""

    fase: str
    inicio: str
    fin: str
    metricas: dict
    retornos: pd.Series
    operaciones: pd.DataFrame

    @property
    def equity(self) -> pd.Series:
        """Curva de capital rebasada a 1,0 al inicio del tramo.

        Se rebasa cada tramo por separado a propósito: encadenarlos daría a
        entender que el capital de fuera de muestra hereda el de dentro, y no
        es así — son dos backtests independientes sobre periodos distintos.
        Lo que interesa comparar es la **forma** de cada curva.
        """
        return (1 + self.retornos).cumprod()

    @property
    def drawdown(self) -> pd.Series:
        eq = self.equity
        return eq / eq.cummax() - 1


@dataclass
class Estrategia:
    id: str
    nombre: str
    equipo: str
    simbolo: str
    timeframe: str
    estado: str
    params: dict
    param_space: dict
    codigo: str
    veto: str | None
    validacion: dict
    config_sha: str
    tramos: dict[str, Tramo]
    # La idea que le dio origen, tal como la produjo el Researcher. Vive en la
    # tabla `ideas` y no en `strategies`, así que sin esto la ficha muestra qué
    # hizo la estrategia y no qué se pretendía que hiciera.
    idea: dict | None = None

    @property
    def dentro(self) -> Tramo:
        return self.tramos["insample"]

    @property
    def fuera(self) -> Tramo:
        return self.tramos["outsample"]

    @property
    def aprobada(self) -> bool:
        return self.estado == "ACTIVE"


_METRICAS = ("sharpe", "sortino", "calmar", "max_dd", "total_return",
             "profit_factor", "expectancy", "n_trades", "win_rate")


def _tramo(fila: sqlite3.Row, base: Path) -> Tramo:
    retornos = pd.Series(dtype=float)
    operaciones = pd.DataFrame()
    if fila["returns_file"]:
        retornos = pd.read_parquet(base / fila["returns_file"])["return"]
    if fila["trades_file"]:
        operaciones = pd.read_parquet(base / fila["trades_file"])
    return Tramo(
        fase=fila["phase"], inicio=fila["period_start"], fin=fila["period_end"],
        metricas={m: fila[m] for m in _METRICAS},
        retornos=retornos, operaciones=operaciones,
    )


def cargar(strategy_id: str, experiment_dir: str | Path = "experiment") -> Estrategia:
    base = Path(experiment_dir)
    conn = connect(base / "experiment.db")
    try:
        s = conn.execute("SELECT * FROM strategies WHERE id = ?", (strategy_id,)).fetchone()
        if s is None:
            raise KeyError(f"No hay ninguna estrategia con id {strategy_id!r} en {base}")

        v = conn.execute(
            "SELECT * FROM validation_reports WHERE strategy_id = ? "
            "ORDER BY created_at DESC LIMIT 1", (strategy_id,)).fetchone()

        tramos = {
            f["phase"]: _tramo(f, base)
            for f in conn.execute(
                "SELECT * FROM backtest_results WHERE strategy_id = ?", (strategy_id,))
        }

        # El payload entero solo existe desde decisions/0047: de las 186 ideas
        # de la primera fábrica, 109 lo tienen y el resto es anterior. Para esas
        # se cae a las columnas que siempre estuvieron, que dicen menos pero no
        # nada. Devolver None cuando falta el payload escondería la mitad de la
        # historia de las ideas más viejas.
        fila_idea = conn.execute(
            "SELECT title, description, source, source_type, strategy_type,"
            " payload FROM ideas WHERE strategy_id = ?", (strategy_id,)).fetchone()
        idea = None
        if fila_idea is not None:
            idea = {k: fila_idea[k] for k in
                    ("title", "description", "source", "source_type",
                     "strategy_type") if fila_idea[k]}
            if fila_idea["payload"]:
                idea.update(json.loads(fila_idea["payload"]))
            idea = idea or None

        ruta_codigo = base / s["code_file"]
        return Estrategia(
            id=s["id"], nombre=s["name"], equipo=s["team"], simbolo=s["symbol"],
            timeframe=s["timeframe"], estado=s["status"],
            params=json.loads(s["best_params"]) if s["best_params"] else {},
            param_space=json.loads(s["param_space"]) if s["param_space"] else {},
            codigo=ruta_codigo.read_text(encoding="utf-8") if ruta_codigo.exists() else "",
            veto=s["veto_reason"], validacion=dict(v) if v else {},
            config_sha=s["config_sha"], tramos=tramos, idea=idea,
        )
    finally:
        conn.close()


def fuente_de_datos(strategy_id: str, experiment_dir: str | Path = "experiment") -> str:
    """De qué proveedor salieron los precios de la sesión que la produjo.

    Cambiar de fuente cambia los resultados, y por eso `sessions` guarda
    `data_source` (decisions/0037): dibujar la referencia con otra fuente
    compararía dos mundos distintos. Si no consta, se usa la configurada.
    """
    from team_agent.config.settings import DATA_SOURCE
    with connect(Path(experiment_dir) / "experiment.db") as c:
        fila = c.execute(
            "SELECT ses.data_source FROM strategies s"
            " JOIN sessions ses ON ses.team = s.team"
            "  AND ses.session_num = s.session_num"
            " WHERE s.id = ?", (strategy_id,)).fetchone()
    return fila[0] if fila and fila[0] else DATA_SOURCE


def listar(experiment_dir: str | Path = "experiment", equipo: str | None = None) -> pd.DataFrame:
    """Inventario de lo persistido, para elegir qué mirar."""
    base = Path(experiment_dir)
    conn = connect(base / "experiment.db")
    try:
        sql = """SELECT s.id, s.team, s.name, s.symbol, s.timeframe, s.status,
                        s.n_trades_is, s.n_trades_oos, s.veto_reason,
                        v.deflated_sharpe, v.plateau_width,
                        (SELECT sharpe FROM backtest_results b
                          WHERE b.strategy_id = s.id AND b.phase='outsample') AS sharpe_oos
                 FROM strategies s
                 LEFT JOIN validation_reports v ON v.strategy_id = s.id"""
        params: tuple = ()
        if equipo:
            sql += " WHERE s.team = ?"
            params = (equipo,)
        sql += " ORDER BY s.created_at DESC"
        return pd.read_sql_query(sql, conn, params=params)
    finally:
        conn.close()
