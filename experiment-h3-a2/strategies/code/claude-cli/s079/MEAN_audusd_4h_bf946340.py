import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "look_n": (5, 30, "int"),
    "pct_lo": (0.05, 0.35, "float"),
    "trend_n": (30, 150, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, look_n, pct_lo, trend_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    roll_high = high.rolling(look_n).max()
    roll_low = low.rolling(look_n).min()
    rng = roll_high - roll_low

    # posición del cierre dentro del rango de las últimas look_n barras (0=min,1=max)
    close_pos_in_range = (close - roll_low) / rng.replace(0, np.nan)

    # retorno acumulado de las últimas look_n barras
    cum_return = close / close.shift(look_n) - 1.0

    # media móvil corta (referencia de rango) y media móvil larga (filtro de tendencia)
    sma_look = close.rolling(look_n).mean()
    sma_trend = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["close_pos_in_range"] = close_pos_in_range
    out["cum_return"] = cum_return
    out["sma_look"] = sma_look
    out["sma_trend"] = sma_trend
    return out


def generate_signals(df, look_n, pct_lo, trend_n, hold_max):
    close = df["close"]
    ind = indicators(df, look_n, pct_lo, trend_n, hold_max)

    close_extreme_low = ind["close_pos_in_range"] <= pct_lo
    return_negative = ind["cum_return"] < 0.0
    trend_intact = close > ind["sma_trend"]

    entries_raw = close_extreme_low & return_negative & trend_intact
    entries_raw = entries_raw.fillna(False)

    exit_cross_sma = close > ind["sma_look"]
    exit_cross_sma = exit_cross_sma.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    idx = df.index
    for i in range(len(idx)):
        ts = idx[i]
        if not in_position:
            if entries_raw.loc[ts]:
                entries.loc[ts] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_cross_sma.loc[ts] or bars_in_trade >= hold_max:
                exits.loc[ts] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits