import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "look_bars": (2, 20, "int"),
    "disloc_thresh": (0.5, 3.0, "float"),
    "atr_len": (10, 120, "int"),
    "act_mult": (0.5, 3.0, "float"),
    "hold_max": (2, 48, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df_a, df_b, look_bars, disloc_thresh, atr_len, act_mult, hold_max):
    look_bars = int(round(look_bars))
    atr_len = int(round(atr_len))

    tr_a = _true_range(df_a)
    tr_b = _true_range(df_b)

    atr_a = tr_a.rolling(atr_len, min_periods=atr_len).mean()
    atr_b = tr_b.rolling(atr_len, min_periods=atr_len).mean()

    ret_a = df_a["close"] / df_a["close"].shift(look_bars) - 1.0
    ret_b = df_b["close"] / df_b["close"].shift(look_bars) - 1.0

    norm_a = (atr_a / df_a["close"]).replace(0.0, np.nan)
    norm_b = (atr_b / df_b["close"]).replace(0.0, np.nan)

    ret_norm_a = ret_a / norm_a
    ret_norm_b = ret_b / norm_b

    diff = ret_norm_b - ret_norm_a

    activity_ratio = tr_b / atr_b.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["ret_norm_a"] = ret_norm_a
    out["ret_norm_b"] = ret_norm_b
    out["diff"] = diff
    out["activity_ratio"] = activity_ratio
    return out


def generate_signals(df_a, df_b, look_bars, disloc_thresh, atr_len, act_mult, hold_max):
    hold_max_i = int(round(hold_max))

    ind = indicators(df_a, df_b, look_bars, disloc_thresh, atr_len, act_mult, hold_max)
    diff = ind["diff"]
    activity_ratio = ind["activity_ratio"]

    n = len(diff)
    diff_vals = diff.to_numpy()
    act_vals = activity_ratio.to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 flat, 1 = largo el spread (long B / short A), -1 = corto el spread
    entry_bar = -1
    prev_diff = np.nan

    for i in range(n):
        d = diff_vals[i]
        a = act_vals[i]
        valid = not (math.isnan(d) or math.isnan(a))

        if position != 0:
            bars_held = i - entry_bar
            cross_zero = False
            if not math.isnan(prev_diff) and not math.isnan(d):
                if position == 1 and prev_diff < 0.0 and d >= 0.0:
                    cross_zero = True
                elif position == -1 and prev_diff > 0.0 and d <= 0.0:
                    cross_zero = True

            if cross_zero or bars_held >= hold_max_i:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0

        if position == 0 and valid:
            if d < -disloc_thresh and a > act_mult:
                entries_long[i] = True
                position = 1
                entry_bar = i
            elif d > disloc_thresh and a > act_mult:
                entries_short[i] = True
                position = -1
                entry_bar = i

        if not math.isnan(d):
            prev_diff = d

    idx = diff.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )