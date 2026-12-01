import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (20, 100, "int"),
    "umbral_rango": (1.2, 4.0, "float"),
    "hold_bars": (1, 4, "int"),
    "rango_lookback": (10, 40, "int"),
}


def indicators(df, n_ma, umbral_rango, hold_bars, rango_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=n_ma, min_periods=n_ma).mean()
    range_rel = (high - low) / close
    range_rel_ma = range_rel.rolling(window=rango_lookback, min_periods=rango_lookback).mean()

    # Condiciones evaluadas sobre la última barra CERRADA (shift(1)) respecto
    # a la barra de entrada, para no usar información no disponible en el
    # momento de abrir la posición (apertura de la barra overnight).
    momentum_ok = close.shift(1) > sma.shift(1)
    range_ok = range_rel.shift(1) <= (umbral_rango * range_rel_ma.shift(1))

    hour = pd.Series(df.index.hour, index=df.index)
    is_close_am_bar = hour == 20

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["range_rel"] = range_rel
    out["range_rel_ma"] = range_rel_ma
    out["momentum_ok"] = momentum_ok.astype(float)
    out["range_ok"] = range_ok.astype(float)
    out["is_close_am_bar"] = is_close_am_bar.astype(float)
    return out


def generate_signals(df, n_ma, umbral_rango, hold_bars, rango_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=n_ma, min_periods=n_ma).mean()
    range_rel = (high - low) / close
    range_rel_ma = range_rel.rolling(window=rango_lookback, min_periods=rango_lookback).mean()

    momentum_ok = close.shift(1) > sma.shift(1)
    range_ok = range_rel.shift(1) <= (umbral_rango * range_rel_ma.shift(1))

    hour = pd.Series(df.index.hour, index=df.index)
    is_close_am_bar = hour == 20

    entries = (is_close_am_bar & momentum_ok & range_ok).fillna(False)

    # Salida hold_bars barras de 4h despues de la apertura de la posicion
    # (sin usar datos futuros: se propaga la marca de entrada hacia adelante
    # en el tiempo mediante shift positivo).
    exits = entries.shift(hold_bars).fillna(False)
    exits = exits.astype(bool)
    entries = entries.astype(bool)

    return entries, exits