import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "ma_n": (10, 60, "int"),
    "k_ext": (0.8, 3.0, "float"),
    "k_obj": (0.1, 1.5, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, atr_n, ma_n, k_ext, k_obj, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean().shift(1)
    ma_close = close.rolling(ma_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    displacement = open_ - close

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma_close"] = ma_close
    out["displacement"] = displacement
    out["displacement_atr"] = displacement / atr
    out["close_pos"] = close_pos
    out["close_below_ma"] = close < ma_close
    return out


def generate_signals(df, atr_n, ma_n, k_ext, k_obj, hold_max):
    ind = indicators(df, atr_n, ma_n, k_ext, k_obj, hold_max)
    close = df["close"]
    open_ = df["open"]

    atr = ind["atr"]
    ma_close = ind["ma_close"]
    close_pos = ind["close_pos"]
    displacement = ind["displacement"]

    bearish = close < open_
    extreme_range = displacement > (k_ext * atr)
    lower_third = close_pos < (1.0 / 3.0)
    below_ma = close < ma_close

    valid = atr.notna() & ma_close.notna() & close_pos.notna()

    entries = bearish & extreme_range & lower_third & below_ma & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    entry_atr = np.nan

    close_vals = close.values
    ma_vals = ma_close.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            target = entry_close + (k_obj * entry_atr)
            cond_ma = (not np.isnan(ma_vals[i])) and (close_vals[i] > ma_vals[i])
            cond_target = (not np.isnan(target)) and (close_vals[i] >= target)
            cond_time = bars_held >= hold_max

            if cond_ma or cond_target or cond_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            entry_close = close_vals[i]
            entry_atr = atr.iloc[i]

    return entries, exits