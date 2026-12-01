import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.2, 2.5, "float"),
    "ma_n": (10, 60, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_n, exp_mult, ma_n, hold_max):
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

    atr = tr.rolling(atr_n).mean()
    atr_prev = atr.shift(1)

    rng = (high - low).replace(0, np.nan)
    mid = (high + low) / 2.0
    center_dist = (close - mid).abs() / rng

    ma = close.rolling(ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["center_dist"] = center_dist
    out["ma"] = ma
    out["close"] = close
    out["expansion_ratio"] = tr / atr_prev
    return out


def generate_signals(df, atr_n, exp_mult, ma_n, hold_max):
    ind = indicators(df, atr_n, exp_mult, ma_n, hold_max)

    tr_prev = ind["tr"].shift(1)
    atr_prev2 = ind["atr_prev"].shift(1)
    center_dist_prev = ind["center_dist"].shift(1)
    close_prev = ind["close"].shift(1)
    ma_prev = ind["ma"].shift(1)

    cond_expansion = tr_prev > (exp_mult * atr_prev2)
    cond_central = center_dist_prev < 0.17
    cond_below_ma = close_prev < ma_prev

    entries = (cond_expansion & cond_central & cond_below_ma).fillna(False)

    close = df["close"]
    ma = ind["ma"]
    tr = ind["tr"]
    atr_prev = ind["atr_prev"]

    exit_ma = (close > ma).fillna(False)
    exit_contraction = (tr < (0.7 * atr_prev)).fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exit_ma_arr = exit_ma.to_numpy()
    exit_contraction_arr = exit_contraction.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exit_ma_arr[i] or exit_contraction_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if entries_arr[i] and not in_position:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits