import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "z_thr": (0.3, 2.5, "float"),
    "atr_cap": (1.2, 3.0, "float"),
    "lookback": (10, 80, "int"),
    "hold_max": (2, 30, "int"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df_a, df_b, atr_len, z_thr, atr_cap, lookback, hold_max):
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    atr_a = _atr(df_a, atr_len)
    atr_b = _atr(df_b, atr_len)

    norm_ret_a = ret_a / atr_a.replace(0, np.nan)
    norm_ret_b = ret_b / atr_b.replace(0, np.nan)

    diff = norm_ret_a - norm_ret_b

    atr_a_mean = atr_a.rolling(lookback, min_periods=lookback).mean()
    atr_b_mean = atr_b.rolling(lookback, min_periods=lookback).mean()

    atr_a_ratio = atr_a / atr_a_mean.replace(0, np.nan)
    atr_b_ratio = atr_b / atr_b_mean.replace(0, np.nan)

    calm = (atr_a_ratio < atr_cap) & (atr_b_ratio < atr_cap)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["norm_ret_a"] = norm_ret_a
    out["norm_ret_b"] = norm_ret_b
    out["diff"] = diff
    out["atr_a_ratio"] = atr_a_ratio
    out["atr_b_ratio"] = atr_b_ratio
    out["calm"] = calm
    return out


def generate_signals(df_a, df_b, atr_len, z_thr, atr_cap, lookback, hold_max):
    ind = indicators(df_a, df_b, atr_len, z_thr, atr_cap, lookback, hold_max)

    diff = ind["diff"]
    calm = ind["calm"].fillna(False)

    valid = diff.notna()

    long_entry_raw = valid & calm & (diff < -z_thr)
    short_entry_raw = valid & calm & (diff > z_thr)

    n = len(df_a)
    long_entries = pd.Series(False, index=df_a.index)
    short_entries = pd.Series(False, index=df_a.index)
    long_exits = pd.Series(False, index=df_a.index)
    short_exits = pd.Series(False, index=df_a.index)

    diff_vals = diff.values
    long_raw = long_entry_raw.values
    short_raw = short_entry_raw.values
    valid_vals = valid.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    entry_bar = -1
    cum_diff_since_entry = 0.0

    long_e = np.zeros(n, dtype=bool)
    short_e = np.zeros(n, dtype=bool)
    long_x = np.zeros(n, dtype=bool)
    short_x = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if long_raw[i]:
                position = 1
                entry_bar = i
                cum_diff_since_entry = 0.0
                long_e[i] = True
            elif short_raw[i]:
                position = -1
                entry_bar = i
                cum_diff_since_entry = 0.0
                short_e[i] = True
        else:
            if valid_vals[i]:
                cum_diff_since_entry += diff_vals[i]

            bars_held = i - entry_bar
            time_exit = bars_held >= hold_max

            if position == 1:
                reversion_exit = valid_vals[i] and (cum_diff_since_entry >= 0.0)
                if reversion_exit or time_exit:
                    long_x[i] = True
                    position = 0
                    entry_bar = -1
                    cum_diff_since_entry = 0.0
            elif position == -1:
                reversion_exit = valid_vals[i] and (cum_diff_since_entry <= 0.0)
                if reversion_exit or time_exit:
                    short_x[i] = True
                    position = 0
                    entry_bar = -1
                    cum_diff_since_entry = 0.0

    long_entries = pd.Series(long_e, index=df_a.index)
    long_exits = pd.Series(long_x, index=df_a.index)
    short_entries = pd.Series(short_e, index=df_a.index)
    short_exits = pd.Series(short_x, index=df_a.index)

    return long_entries, long_exits, short_entries, short_exits