import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "look": (30, 150, "int"),
    "q_pct": (5.0, 30.0, "float"),
    "ma_n": (10, 100, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, look, q_pct, ma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1.0 / atr_n, min_periods=atr_n, adjust=False).mean()

    atr_q = atr.rolling(look, min_periods=look).quantile(q_pct / 100.0)
    atr_median = atr.rolling(look, min_periods=look).median()

    midpoint = (high + low) / 2.0
    ma_close = close.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_q_threshold"] = atr_q
    out["atr_median"] = atr_median
    out["midpoint"] = midpoint
    out["close_above_mid"] = (close > midpoint).astype(float)
    out["ma_close"] = ma_close
    out["close_above_ma"] = (close > ma_close).astype(float)
    return out


def generate_signals(df, atr_n, look, q_pct, ma_n, hold_max):
    ind = indicators(df, atr_n, look, q_pct, ma_n, hold_max)

    atr = ind["atr"]
    atr_q_threshold = ind["atr_q_threshold"]
    atr_median = ind["atr_median"]
    close = df["close"]
    midpoint = ind["midpoint"]
    ma_close = ind["ma_close"]

    valid = atr.notna() & atr_q_threshold.notna() & atr_median.notna() & ma_close.notna()

    contraction = atr < atr_q_threshold
    upper_half = close > midpoint
    above_ma = close > ma_close

    entries = valid & contraction & upper_half & above_ma
    entries = entries.fillna(False)

    expansion_exit = valid & (atr > atr_median)
    expansion_exit = expansion_exit.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entries_arr = entries.to_numpy()
    expansion_arr = expansion_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if expansion_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits