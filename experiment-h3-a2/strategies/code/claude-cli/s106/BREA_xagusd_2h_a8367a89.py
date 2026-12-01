import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_breakout": (5, 30, "int"),
    "m_range": (5, 20, "int"),
    "contraction_factor": (0.4, 1.0, "float"),
    "max_hold": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_breakout, m_range, contraction_factor, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    exit_lookback = max(1, n_breakout // 2)

    tr = _true_range(df)

    # Rango medio verdadero de las ultimas m_range barras, rezagado una
    # barra para NO incluir la propia barra de ruptura: si se incluyera,
    # una ruptura fuerte inflaria su propio rango y anularia la condicion
    # de contraccion, contradiciendo la señal de entrada.
    short_range_raw = tr.rolling(window=m_range).mean()
    short_range = short_range_raw.shift(1)

    # Media de ese rango corto sobre una ventana 4 veces mas larga,
    # tambien rezagada para usar solo informacion previa a la barra actual.
    long_range = short_range_raw.rolling(window=4 * m_range).mean().shift(1)

    contraction_threshold = long_range * contraction_factor

    prior_high = high.rolling(window=n_breakout).max().shift(1)
    prior_low = low.rolling(window=exit_lookback).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["short_range"] = short_range
    out["long_range"] = long_range
    out["contraction_threshold"] = contraction_threshold
    out["prior_high"] = prior_high
    out["prior_low"] = prior_low
    out["close"] = close
    return out


def generate_signals(df, n_breakout, m_range, contraction_factor, max_hold):
    ind = indicators(df, n_breakout, m_range, contraction_factor, max_hold)

    close = df["close"]

    breakout = close > ind["prior_high"]
    contraction = ind["short_range"] < ind["contraction_threshold"]

    entries = (breakout & contraction).fillna(False)

    price_exit = (close < ind["prior_low"]).fillna(False)

    n = len(df)
    entry_positions = pd.Series(
        np.where(entries.values, np.arange(n), np.nan), index=df.index
    ).ffill()
    bars_since_entry = np.arange(n) - entry_positions.values
    has_entry = entry_positions.notna()
    time_exit = pd.Series(bars_since_entry >= max_hold, index=df.index) & has_entry
    time_exit = time_exit.fillna(False)

    exits = (price_exit | time_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits