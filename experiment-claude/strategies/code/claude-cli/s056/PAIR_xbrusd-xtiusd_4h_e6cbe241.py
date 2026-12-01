import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 500, "int"),
    "pct_low": (2.0, 20.0, "float"),
    "vol_lookback": (10, 60, "int"),
    "vol_median_window": (100, 400, "int"),
    "hold_max": (10, 120, "int"),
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


def indicators(df_a, df_b, lookback, pct_low, vol_lookback, vol_median_window, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    ratio = np.log(a["close"]) - np.log(b["close"])

    roll = ratio.rolling(window=lookback, min_periods=lookback)
    median = roll.median()
    low_thresh = roll.quantile(pct_low / 100.0)
    high_thresh = roll.quantile(1.0 - pct_low / 100.0)

    tr_a = _true_range(a)
    tr_b = _true_range(b)
    atr_a = tr_a.rolling(window=vol_lookback, min_periods=vol_lookback).mean()
    atr_b = tr_b.rolling(window=vol_lookback, min_periods=vol_lookback).mean()
    avg_atr = (atr_a + atr_b) / 2.0

    atr_median_ref = avg_atr.rolling(window=vol_median_window, min_periods=vol_median_window).median()

    vol_ok = avg_atr > atr_median_ref

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "median": median,
            "low_thresh": low_thresh,
            "high_thresh": high_thresh,
            "avg_atr": avg_atr,
            "atr_median_ref": atr_median_ref,
            "vol_ok": vol_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, pct_low, vol_lookback, vol_median_window, hold_max):
    ind = indicators(df_a, df_b, lookback, pct_low, vol_lookback, vol_median_window, hold_max)

    idx = ind.index
    ratio = ind["ratio"]
    median = ind["median"]
    low_thresh = ind["low_thresh"]
    high_thresh = ind["high_thresh"]
    vol_ok = ind["vol_ok"].fillna(False)

    valid = ratio.notna() & median.notna() & low_thresh.notna() & high_thresh.notna()

    raw_long_entry = valid & vol_ok & (ratio < low_thresh)
    raw_short_entry = valid & vol_ok & (ratio > high_thresh)

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    ratio_vals = ratio.values
    median_vals = median.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values

    for i in range(n):
        r = ratio_vals[i]
        m = median_vals[i]
        valid_bar = not (np.isnan(r) or np.isnan(m))

        if position == 0:
            if raw_long_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            crossed_median = valid_bar and (r >= m)
            timed_out = bars_in_pos >= hold_max
            if crossed_median or timed_out:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            crossed_median = valid_bar and (r <= m)
            timed_out = bars_in_pos >= hold_max
            if crossed_median or timed_out:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short