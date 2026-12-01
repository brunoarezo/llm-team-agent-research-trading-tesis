import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_corto": (5, 20, "int"),
    "atr_largo": (30, 80, "int"),
    "comp_thr": (0.4, 0.9, "float"),
    "exp_thr": (1.0, 1.6, "float"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, atr_corto, atr_largo, comp_thr, exp_thr, hold_max):
    atr_short = _atr(df, atr_corto)
    atr_long = _atr(df, atr_largo)
    ratio = atr_short / atr_long

    # Máximo de las últimas atr_corto barras CERRADAS (excluye la barra actual)
    rolling_high = df["high"].rolling(atr_corto, min_periods=atr_corto).max().shift(1)
    sma200 = df["close"].rolling(200, min_periods=200).mean()
    sma_short = df["close"].rolling(atr_corto, min_periods=atr_corto).mean()

    compressed = ratio < comp_thr
    expanded = ratio > exp_thr

    out = pd.DataFrame(index=df.index)
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["ratio"] = ratio
    out["rolling_high"] = rolling_high
    out["sma200"] = sma200
    out["sma_short"] = sma_short
    out["compressed"] = compressed
    out["expanded"] = expanded
    return out


def generate_signals(df, atr_corto, atr_largo, comp_thr, exp_thr, hold_max):
    ind = indicators(df, atr_corto, atr_largo, comp_thr, exp_thr, hold_max)

    close = df["close"]
    compressed = ind["compressed"].fillna(False)
    breakout = close > ind["rolling_high"]
    trend_ok = close > ind["sma200"]

    # Compresión reciente: la barra actual o alguna de las 3 anteriores estuvo comprimida
    recent_compression = compressed.copy()
    for i in range(1, 4):
        recent_compression = recent_compression | compressed.shift(i).fillna(False)

    raw_entry = recent_compression & breakout & trend_ok
    raw_entry = raw_entry.fillna(False)

    exit_condition = (ind["expanded"].fillna(False)) & (close < ind["sma_short"])

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_condition.iloc[i] or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits