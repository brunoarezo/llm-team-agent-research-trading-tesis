import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (5, 30, "int"),
    "ma_lenta": (20, 80, "int"),
    "atr_len": (5, 30, "int"),
    "atr_mult_window": (3, 8, "int"),
    "hold_max": (10, 80, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, ma_rapida, ma_lenta, atr_len, atr_mult_window, hold_max):
    close = df["close"]

    ma_fast = close.rolling(ma_rapida).mean()
    ma_slow = close.rolling(ma_lenta).mean()

    tr = _true_range(df)
    atr = tr.rolling(atr_len).mean()
    median_window = atr_len * atr_mult_window
    atr_median = atr.rolling(median_window).median()

    contracted_range = atr < atr_median

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["contracted_range"] = contracted_range
    return out


def generate_signals(df, ma_rapida, ma_lenta, atr_len, atr_mult_window, hold_max):
    ind = indicators(df, ma_rapida, ma_lenta, atr_len, atr_mult_window, hold_max)
    close = df["close"]

    ma_fast = ind["ma_fast"]
    ma_slow = ind["ma_slow"]
    contracted_range = ind["contracted_range"]

    close_above_slow = close > ma_slow
    fast_above_slow = ma_fast > ma_slow

    entry_cond = (close_above_slow & fast_above_slow & contracted_range).fillna(False)
    exit_cond_ma = (close < ma_fast).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entry_cond.values
    exit_vals = exit_cond_ma.values
    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_vals[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits