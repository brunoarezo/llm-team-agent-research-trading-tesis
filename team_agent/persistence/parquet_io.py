"""Series temporales en Parquet: retornos y operaciones.

Columnar, mucho más rápido de leer que CSV y es lo que consume el HRP para
construir la matriz de correlaciones.

Estructura (bibliografía/diagrama-y-especificaciones-team-agent.md §6):
    experiment/backtests/{strategy_id}/{phase}_returns.parquet
    experiment/backtests/{strategy_id}/{phase}_trades.parquet
    experiment/portfolios/{team}/session_{n}_returns.parquet
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COMPRESSION = "zstd"


def _write(df: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression=COMPRESSION)
    return str(path)


def write_returns(
    strategy_id: str, phase: str, returns: pd.DataFrame, experiment_dir: str | Path
) -> str:
    path = Path(experiment_dir) / "backtests" / strategy_id / f"{phase}_returns.parquet"
    return _write(returns, path)


def write_trades(
    strategy_id: str, phase: str, trades: pd.DataFrame, experiment_dir: str | Path
) -> str:
    path = Path(experiment_dir) / "backtests" / strategy_id / f"{phase}_trades.parquet"
    return _write(trades, path)


def write_portfolio_returns(
    team: str, session_num: int, returns: pd.DataFrame, experiment_dir: str | Path
) -> str:
    path = Path(experiment_dir) / "portfolios" / team / f"session_{session_num:03d}_returns.parquet"
    return _write(returns, path)


def read_parquet(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)
