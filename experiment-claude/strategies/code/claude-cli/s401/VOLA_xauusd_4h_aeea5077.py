import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_fast": (5, 25, "int"),
    "atr_slow": (35, 100, "int"),
    "comp_ratio": (0.5, 0.9, "float"),
    "hold_bars": (8, 45, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_fast, atr_slow, comp_ratio, hold_bars):
    tr = _true_range(df)

    atr_fast_val = tr.rolling(atr_fast, min_periods=atr_fast).mean()
    atr_slow_val = tr.rolling(atr_slow, min_periods=atr_slow).mean()

    comp_ratio_series = atr_fast_val / atr_slow_val
    close_ma_fast = df["close"].rolling(atr_fast, min_periods=atr_fast).mean()

    low_fast_min = df["low"].rolling(atr_fast, min_periods=atr_fast).min()

    out = pd.DataFrame(index=df.index)
    out["atr_fast_val"] = atr_fast_val
    out["atr_slow_val"] = atr_slow_val
    out["comp_ratio_series"] = comp_ratio_series
    out["close_ma_fast"] = close_ma_fast
    out["low_fast_min"] = low_fast_min
    return out


def generate_signals(df, atr_fast, atr_slow, comp_ratio, hold_bars):
    ind = indicators(df, atr_fast, atr_slow, comp_ratio, hold_bars)

    close = df["close"]

    compressed = ind["comp_ratio_series"] < comp_ratio
    above_own_mean = close > ind["close_ma_fast"]

    valid = ind["comp_ratio_series"].notna() & ind["close_ma_fast"].notna()

    entries = compressed & above_own_mean & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    expansion_done = ind["atr_fast_val"] >= ind["atr_slow_val"]
    stop_level = ind["low_fast_min"]

    in_position = False
    entry_idx = -1
    stop_at_entry = np.nan

    entries_arr = entries.to_numpy()
    expansion_arr = expansion_done.to_numpy()
    stop_arr = stop_level.to_numpy()
    close_arr = close.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            if not np.isnan(expansion_arr[i]) and expansion_arr[i]:
                exit_now = True
            if bars_held >= hold_bars:
                exit_now = True
            if not np.isnan(stop_at_entry) and close_arr[i] < stop_at_entry:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                stop_at_entry = np.nan
        else:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                stop_at_entry = stop_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits