import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 80, "int"),
    "ma_slow": (50, 320, "int"),
    "slope_bars": (3, 40, "int"),
    "max_hold": (20, 200, "int"),
    "exit_atr": (1.0, 7.0, "float"),
}


def _build_ratio(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]
    ratio = a["close"] / b["close"]
    high_r = a["high"] / b["low"].replace(0, np.nan)
    low_r = a["low"] / b["high"].replace(0, np.nan)
    high_r = pd.concat([high_r, ratio], axis=1).max(axis=1)
    low_r = pd.concat([low_r, ratio], axis=1).min(axis=1)
    return idx, ratio, high_r, low_r


def indicators(df_a, df_b, ma_fast, ma_slow, slope_bars, max_hold, exit_atr):
    idx, ratio, high_r, low_r = _build_ratio(df_a, df_b)

    sma_fast = ratio.rolling(ma_fast).mean()
    sma_slow = ratio.rolling(ma_slow).mean()
    sma_fast_prev = sma_fast.shift(slope_bars)
    slope = sma_fast - sma_fast_prev

    prev_close = ratio.shift(1)
    tr = pd.concat(
        [
            (high_r - low_r).abs(),
            (high_r - prev_close).abs(),
            (low_r - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    above = sma_fast > sma_slow
    below = sma_fast < sma_slow

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["slope"] = slope
    out["atr"] = atr
    out["above"] = above
    out["below"] = below
    return out


def generate_signals(df_a, df_b, ma_fast, ma_slow, slope_bars, max_hold, exit_atr):
    ind = indicators(df_a, df_b, ma_fast, ma_slow, slope_bars, max_hold, exit_atr)
    ratio = ind["ratio"]
    above = ind["above"].fillna(False)
    below = ind["below"].fillna(False)
    slope = ind["slope"]
    atr = ind["atr"]

    cheap_cond = above & (slope > 0)
    expensive_cond = below & (slope < 0)

    n = len(ind)
    entries_long = pd.Series(False, index=ind.index)
    exits_long = pd.Series(False, index=ind.index)
    entries_short = pd.Series(False, index=ind.index)
    exits_short = pd.Series(False, index=ind.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    entry_bar = -1
    entry_price = np.nan

    cheap_arr = cheap_cond.to_numpy()
    expensive_arr = expensive_cond.to_numpy()
    ratio_arr = ratio.to_numpy()
    atr_arr = atr.to_numpy()

    for i in range(n):
        r = ratio_arr[i]
        a = atr_arr[i]
        valid_atr = not np.isnan(a)

        if position == 1:
            reverse = expensive_arr[i]
            held_too_long = (i - entry_bar) >= max_hold
            stop_hit = (
                valid_atr
                and not np.isnan(entry_price)
                and (entry_price - r) >= exit_atr * a
            )
            if reverse or held_too_long or stop_hit:
                exits_long.iloc[i] = True
                position = 0
        elif position == -1:
            reverse = cheap_arr[i]
            held_too_long = (i - entry_bar) >= max_hold
            stop_hit = (
                valid_atr
                and not np.isnan(entry_price)
                and (r - entry_price) >= exit_atr * a
            )
            if reverse or held_too_long or stop_hit:
                exits_short.iloc[i] = True
                position = 0

        if position == 0:
            if cheap_arr[i]:
                entries_long.iloc[i] = True
                position = 1
                entry_bar = i
                entry_price = r
            elif expensive_arr[i]:
                entries_short.iloc[i] = True
                position = -1
                entry_bar = i
                entry_price = r

    return entries_long, exits_long, entries_short, exits_short