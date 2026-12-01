import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (50, 400, "int"),
    "pullback_len": (3, 25, "int"),
    "max_hold_bars": (5, 40, "int"),
}


def indicators(df, trend_len, pullback_len, max_hold_bars):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    sma_trend = close.rolling(trend_len).mean()
    sma_trend_prev = sma_trend.shift(20)

    # Mínimo y máximo de las `pullback_len` barras ANTERIORES a la actual
    # (excluye la barra en curso mediante shift(1), sin usar información futura).
    prior_low_min = low.rolling(pullback_len).min().shift(1)
    prior_high_max = high.rolling(pullback_len).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_prev20"] = sma_trend_prev
    out["trend_rising"] = (sma_trend - sma_trend_prev)
    out["prior_low_min"] = prior_low_min
    out["prior_high_max"] = prior_high_max
    out["close"] = close
    out["low"] = low
    return out


def generate_signals(df, trend_len, pullback_len, max_hold_bars):
    close = df["close"]
    low = df["low"]

    sma_trend = close.rolling(trend_len).mean()
    sma_trend_prev = sma_trend.shift(20)

    prior_low_min = low.rolling(pullback_len).min().shift(1)
    prior_high_max = df["high"].rolling(pullback_len).max().shift(1)

    structure_up = (close > sma_trend) & (sma_trend > sma_trend_prev)
    touches_pullback = low <= prior_low_min

    entries_raw = (structure_up & touches_pullback).fillna(False)

    # Señal base de salida: retroceso completado (cierre supera el máximo
    # previo de las pullback_len barras) o estructura mayor rota.
    pullback_done = close > prior_high_max
    structure_broken = close < sma_trend
    base_exit_raw = (pullback_done | structure_broken).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_vals = entries_raw.to_numpy()
    base_exit_vals = base_exit_raw.to_numpy()

    entries_out = entries.to_numpy().copy()
    exits_out = exits.to_numpy().copy()

    n = len(df)
    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if base_exit_vals[i] or bars_in_trade >= max_hold_bars:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits