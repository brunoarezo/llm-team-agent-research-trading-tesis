"""Carga de OHLCV histórico — el único input que entra al backtesting.

Universo, fuentes y fechas de inicio: decisions/0005, 0010 y 0011.
  · Fuente oficial: Dukascopy (público, reproducible por terceros).
  · Fuente de control: broker, solo para el análisis de robustez.
  · Crypto: del bróker, como el resto (decisions/0131); ccxt/Binance quedó descartado.

FILTRADO DE RELLENO — obligatorio
    Dukascopy rellena hacia adelante los periodos sin negociación, emitiendo
    barras con open=high=low=close y volumen 0. El broker no lo hace. Medido
    sobre el período común, filtrar esas barras recupera esencialmente el mismo
    conteo que el broker (ratio 1.00 en FX, metales y energía; 0.93 en índices),
    así que el relleno es filtrable sin pérdida de información real.
    Backtestear sin filtrar produciría operaciones sobre precios que nunca se
    negociaron.

ZONA HORARIA
    Los timestamps NO son UTC: ambos corpus están en hora del broker IC Markets
    (Nueva York + 7 h, GMT+2 invierno / GMT+3 verano, atado al DST de EE.UU.).
    Toda estrategia anclada a sesión depende de esta convención.

Los parquet en data/ se guardan CRUDOS. El filtrado ocurre en la carga, para
que el dato original quede auditable.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from team_agent.config.universe import BY_SYMBOL

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"

TIMEFRAMES = ("15min", "30min", "1h", "2h", "4h")

_OHLCV_AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
}


def drop_padding(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina las barras rellenadas: planas y sin volumen.

    La condición exige ambas cosas. Una barra plana con volumen es una barra
    real en la que el precio no se movió, y esa sí se conserva.
    """
    flat = (
        (df["open"] == df["high"])
        & (df["high"] == df["low"])
        & (df["low"] == df["close"])
    )
    return df[~(flat & (df["volume"] == 0))]


def resample(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Remuestrea desde la base de 5 minutos.

    Se descartan los periodos vacíos que genera el remuestreo sobre datos ya
    filtrados: sin esto reaparecerían como barras sintéticas con NaN.
    """
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"Timeframe no soportado: {timeframe!r}. Usar {TIMEFRAMES}.")
    return df.resample(timeframe, label="left", closed="left").agg(_OHLCV_AGG).dropna()


def load(
    symbol: str,
    timeframe: str,
    source: str = "broker",
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Carga un instrumento listo para backtestear.

    Aplica, en orden: fecha de inicio utilizable del universo, filtrado de
    relleno y remuestreo al timeframe pedido.

    `start` sobreescribe la fecha del universo pero NUNCA por debajo de ella:
    esas fechas salen de medir la calidad del histórico (decisions/0011) y
    adelantarlas metería tramos con densidad de barras incomparable.
    """
    path = DATA_ROOT / source / f"{symbol}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Sin datos ingestados para {symbol!r} en {source!r}: {path}")

    df = pd.read_parquet(path)

    floor = BY_SYMBOL[symbol].start if symbol in BY_SYMBOL else None
    if floor is not None:
        effective = max(start, floor) if start else floor
        df = df.loc[effective:]
    elif start:
        df = df.loc[start:]

    if end:
        df = df.loc[:end]

    return resample(drop_padding(df), timeframe)
