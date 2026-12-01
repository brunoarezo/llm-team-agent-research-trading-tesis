"""El reparto vigente entre las aprobadas de un equipo, listo para mirar.

QUÉ AÑADE SOBRE `run_portfolio_creator`
    El agente reparte y calcula el rendimiento del conjunto. Eso contesta *qué*
    rinde el portfolio y no contesta la pregunta que hace quien lo mira: **¿el
    HRP aportó algo?** Para eso hacen falta dos comparaciones que el agente no
    calcula porque no las necesita —repartir en partes iguales, y quedarse con
    la mejor estrategia sola— sobre el mismo calendario y las mismas escalas.

    Si la curva del HRP no le gana a partes iguales, el reparto sofisticado no
    está aportando, y eso tiene que poder verse.

POR QUÉ ES POR EQUIPO Y NUNCA GLOBAL
    Cada equipo tiene su propia base. Un portfolio que mezclara kimi con
    claude-cli inventaría un equipo que no existe y que la tesis no compara.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from team_agent.agents.portfolio_creator import (
    escalar_a_volatilidad_comun, matriz_de_retornos, run_portfolio_creator)
from team_agent.backtesting.deflated_sharpe import PERIODS_PER_YEAR
from team_agent.config.settings import PORTFOLIO_MIN_ESTRATEGIAS
from team_agent.persistence.db import connect


@dataclass
class PortfolioActual:
    equipo: str
    pesos: dict[str, float]
    nombres: dict[str, str]
    curva: pd.Series
    curva_iguales: pd.Series
    curva_mejor: pd.Series
    id_mejor: str | None
    sharpe: float
    max_drawdown: float
    correlacion_media: float
    correlaciones: pd.DataFrame
    concentracion: float
    apalancamiento_maximo: float
    escalas: dict[str, float] = field(default_factory=dict)
    excluidas: dict[str, str] = field(default_factory=dict)
    n_estrategias: int = 0
    minimo_de_sesion: int = PORTFOLIO_MIN_ESTRATEGIAS


def _vacio(equipo: str, excluidas: dict[str, str] | None = None,
           nombres: dict[str, str] | None = None) -> PortfolioActual:
    return PortfolioActual(
        equipo=equipo, pesos={}, nombres=nombres or {},
        curva=pd.Series(dtype=float), curva_iguales=pd.Series(dtype=float),
        curva_mejor=pd.Series(dtype=float), id_mejor=None, sharpe=0.0,
        max_drawdown=0.0, correlacion_media=float("nan"),
        correlaciones=pd.DataFrame(), concentracion=0.0,
        apalancamiento_maximo=1.0, excluidas=excluidas or {}, n_estrategias=0)


def _sharpe(retornos: pd.Series) -> float:
    sd = float(retornos.std())
    if sd < 1e-12:
        return 0.0
    return float(retornos.mean() / sd * np.sqrt(PERIODS_PER_YEAR["1h"]))


def portfolio_actual(experiment_dir, fase: str = "outsample") -> PortfolioActual:
    base = Path(experiment_dir)
    with connect(base / "experiment.db") as c:
        filas = c.execute(
            "SELECT s.id, s.team, s.name, b.returns_file"
            " FROM strategies s"
            " LEFT JOIN backtest_results b"
            "   ON b.strategy_id = s.id AND b.phase = ?"
            " WHERE s.status = 'ACTIVE'", (fase,)).fetchall()

    equipo = filas[0][1] if filas else ""
    nombres = {f[0]: f[2] for f in filas}

    series: dict[str, pd.Series] = {}
    sin_serie: dict[str, str] = {}
    for sid, _, _, rf in filas:
        if not rf or not (base / rf).exists():
            sin_serie[sid] = "no quedó el parquet de retornos"
            continue
        s = pd.read_parquet(base / rf)["return"]
        # A barra horaria común, como hace el runner: viven en timeframes
        # distintos y una matriz mezclada no se puede correlacionar.
        series[sid] = s.resample("1h").sum()

    if len(series) < 2:
        return _vacio(equipo, sin_serie, nombres)

    r = run_portfolio_creator(series, periodos_por_ano=PERIODS_PER_YEAR["1h"])
    excluidas = {**sin_serie, **r.excluidas}
    if not r.pesos:
        return _vacio(equipo, excluidas, nombres)

    # Las comparaciones se arman sobre EXACTAMENTE las que entraron al reparto:
    # incluir a las excluidas daría a partes iguales una ventaja que el HRP no
    # tuvo, y la comparación dejaría de significar nada.
    dentro = {sid: s for sid, s in series.items() if sid in r.pesos}
    marco = matriz_de_retornos(dentro)
    if len(dentro) > 1:
        marco, _ = escalar_a_volatilidad_comun(marco)

    iguales = marco.mean(axis=1)
    sharpes = {col: _sharpe(marco[col]) for col in marco.columns}
    id_mejor = max(sharpes, key=lambda k: sharpes[k]) if sharpes else None

    return PortfolioActual(
        equipo=equipo,
        pesos=r.pesos,
        nombres={k: v for k, v in nombres.items() if k in r.pesos},
        curva=(1 + r.retornos).cumprod(),
        curva_iguales=(1 + iguales).cumprod(),
        curva_mejor=(1 + marco[id_mejor]).cumprod() if id_mejor else pd.Series(dtype=float),
        id_mejor=id_mejor,
        sharpe=r.sharpe,
        max_drawdown=r.max_drawdown,
        correlacion_media=r.correlacion_media,
        correlaciones=marco.corr(),
        concentracion=r.concentracion,
        apalancamiento_maximo=r.apalancamiento_maximo,
        escalas=r.escalas,
        excluidas=excluidas,
        n_estrategias=r.n_estrategias,
    )
