import pandas as pd
import numpy as np


PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "atr_long": (20, 120, "int"),
    "ratio_contraccion": (0.5, 0.95, "float"),
    "hold_bars": (5, 60, "int"),
    "atr_mult": (1.0, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, atr_long, ratio_contraccion, hold_bars, atr_mult):
    tr = _true_range(df)

    atr_short = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_ma = atr_short.rolling(window=atr_long, min_periods=atr_long).mean()

    mid_price = (df["high"] + df["low"]) / 2.0
    close_above_mid = (df["close"] > mid_price).astype(float)

    atr_ratio = atr_short / atr_ma
    contraction_flag = (atr_short < atr_ma * ratio_contraccion).astype(float)

    out = pd.DataFrame(
        {
            "atr_short": atr_short,
            "atr_ma": atr_ma,
            "atr_ratio": atr_ratio,
            "mid_price": mid_price,
            "close_above_mid": close_above_mid,
            "contraction_flag": contraction_flag,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, atr_long, ratio_contraccion, hold_bars, atr_mult):
    ind = indicators(df, atr_n, atr_long, ratio_contraccion, hold_bars, atr_mult)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()

    atr_short = ind["atr_short"].to_numpy()
    atr_ma = ind["atr_ma"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position_open = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        a_short = atr_short[i]
        a_ma = atr_ma[i]

        if np.isnan(a_short) or np.isnan(a_ma):
            continue

        if not position_open:
            contraction = a_short < a_ma * ratio_contraccion
            strong_close = close[i] > (high[i] + low[i]) / 2.0
            if contraction and strong_close:
                entries[i] = True
                position_open = True
                entry_price = close[i]
                entry_atr = a_short
                bars_held = 0
        else:
            bars_held += 1
            expansion = a_short > a_ma
            stop_level = entry_price - atr_mult * entry_atr
            stop_hit = low[i] <= stop_level
            time_exit = bars_held >= hold_bars

            if expansion or stop_hit or time_exit:
                exits[i] = True
                position_open = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits