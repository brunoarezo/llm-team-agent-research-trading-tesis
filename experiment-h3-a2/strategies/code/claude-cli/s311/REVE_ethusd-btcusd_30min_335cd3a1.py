import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "disloc_n": (2, 12, "int"),
    "vol_n": (30, 150, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "range_mult": (1.2, 4.0, "float"),
    "rec_frac": (0.2, 0.8, "float"),
}


def _prep(df_a, df_b, disloc_n, vol_n):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx].sort_index()
    b = df_b.loc[idx].sort_index()

    s = np.log(a["close"] / b["close"])
    ds = s - s.shift(disloc_n)
    ds_std = ds.rolling(vol_n).std()

    prev_close_a = a["close"].shift(1)
    prev_close_b = b["close"].shift(1)
    tr_a = pd.concat(
        [
            a["high"] - a["low"],
            (a["high"] - prev_close_a).abs(),
            (a["low"] - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr_b = pd.concat(
        [
            b["high"] - b["low"],
            (b["high"] - prev_close_b).abs(),
            (b["low"] - prev_close_b).abs(),
        ],
        axis=1,
    ).max(axis=1)

    tr_a_avg = tr_a.rolling(vol_n).mean()
    tr_b_avg = tr_b.rolling(vol_n).mean()

    return a, b, s, ds, ds_std, tr_a, tr_b, tr_a_avg, tr_b_avg


def indicators(df_a, df_b, disloc_n, vol_n, k_sigma, range_mult, rec_frac):
    a, b, s, ds, ds_std, tr_a, tr_b, tr_a_avg, tr_b_avg = _prep(
        df_a, df_b, disloc_n, vol_n
    )

    z = ds / ds_std

    cheap_cond = (ds < -k_sigma * ds_std) & (tr_a > range_mult * tr_a_avg)
    rich_cond = (ds > k_sigma * ds_std) & (tr_b > range_mult * tr_b_avg)

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["ds"] = ds
    out["ds_std"] = ds_std
    out["z"] = z
    out["tr_a"] = tr_a
    out["tr_b"] = tr_b
    out["tr_a_avg"] = tr_a_avg
    out["tr_b_avg"] = tr_b_avg
    out["cheap_cond"] = cheap_cond
    out["rich_cond"] = rich_cond
    return out


def generate_signals(df_a, df_b, disloc_n, vol_n, k_sigma, range_mult, rec_frac):
    ind = indicators(df_a, df_b, disloc_n, vol_n, k_sigma, range_mult, rec_frac)
    s = ind["s"]
    n = len(s)

    entries_long = pd.Series(False, index=s.index)
    exits_long = pd.Series(False, index=s.index)
    entries_short = pd.Series(False, index=s.index)
    exits_short = pd.Series(False, index=s.index)

    cheap = ind["cheap_cond"].fillna(False).to_numpy()
    rich = ind["rich_cond"].fillna(False).to_numpy()
    s_vals = s.to_numpy()

    hold_max = int(disloc_n * 10)  # placeholder, replaced below

    pos = 0  # 0 flat, 1 long spread, -1 short spread
    entry_i = None
    s_ref = None  # value of s at disloc_n bars before entry
    extreme = None  # most extreme s reached since entry

    for i in range(n):
        if pos == 0:
            if i - disloc_n >= 0 and cheap[i] and not rich[i]:
                pos = 1
                entry_i = i
                s_ref = s_vals[i - disloc_n]
                extreme = s_vals[i]
                entries_long.iloc[i] = True
            elif i - disloc_n >= 0 and rich[i] and not cheap[i]:
                pos = -1
                entry_i = i
                s_ref = s_vals[i - disloc_n]
                extreme = s_vals[i]
                entries_short.iloc[i] = True
        else:
            cur = s_vals[i]
            if pos == 1:
                if cur < extreme:
                    extreme = cur
                target = s_ref - rec_frac * (s_ref - extreme)
                bars_held = i - entry_i
                if cur >= target or bars_held >= hold_max:
                    exits_long.iloc[i] = True
                    pos = 0
                    entry_i = None
                    s_ref = None
                    extreme = None
            elif pos == -1:
                if cur > extreme:
                    extreme = cur
                target = s_ref - rec_frac * (s_ref - extreme)
                bars_held = i - entry_i
                if cur <= target or bars_held >= hold_max:
                    exits_short.iloc[i] = True
                    pos = 0
                    entry_i = None
                    s_ref = None
                    extreme = None

    return entries_long, exits_long, entries_short, exits_short