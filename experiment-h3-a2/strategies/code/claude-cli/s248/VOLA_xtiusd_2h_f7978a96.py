import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_comp": (5, 30, "int"),
    "pct_comp": (0.05, 0.35, "float"),
    "k_atr": (0.0, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
}

_DIST_WINDOW = 250


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def _pct_rank_last(x):
    last = x[-1]
    valid = x[~np.isnan(x)]
    if valid.size == 0:
        return np.nan
    return float((valid <= last).sum()) / float(valid.size)


def indicators(df, n_comp, pct_comp, k_atr, atr_n, hold_max):
    n_comp = int(n_comp)
    atr_n = int(atr_n)
    hold_max = int(hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prior = atr.shift(1)

    avg_range_comp = tr.rolling(n_comp, min_periods=n_comp).mean()
    avg_range_comp_prior = avg_range_comp.shift(1)

    min_periods = min(_DIST_WINDOW, max(30, n_comp * 2))
    range_percentile = avg_range_comp_prior.rolling(
        _DIST_WINDOW, min_periods=min_periods
    ).apply(_pct_rank_last, raw=True)

    rolling_high_prior = high.rolling(n_comp, min_periods=n_comp).max().shift(1)
    rolling_low_prior = low.rolling(n_comp, min_periods=n_comp).min().shift(1)

    breakout_level = rolling_high_prior + k_atr * atr_prior

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_prior"] = atr_prior
    out["avg_range_comp_prior"] = avg_range_comp_prior
    out["range_percentile"] = range_percentile
    out["rolling_high_prior"] = rolling_high_prior
    out["rolling_low_prior"] = rolling_low_prior
    out["breakout_level"] = breakout_level
    out["close"] = close
    return out


def generate_signals(df, n_comp, pct_comp, k_atr, atr_n, hold_max):
    n_comp = int(n_comp)
    atr_n = int(atr_n)
    hold_max = int(hold_max)

    ind = indicators(df, n_comp, pct_comp, k_atr, atr_n, hold_max)

    close = df["close"]
    range_percentile = ind["range_percentile"]
    breakout_level = ind["breakout_level"]
    rolling_low_prior = ind["rolling_low_prior"]

    compression_flag = (range_percentile <= pct_comp).fillna(False)
    breakout_flag = (close > breakout_level).fillna(False)
    entries_raw = (compression_flag & breakout_flag).to_numpy()

    below_low_flag = (close < rolling_low_prior).fillna(False).to_numpy()
    expansion_exhausted_flag = (range_percentile >= 0.5).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entries_raw[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            exit_now = (
                below_low_flag[i]
                or bars_held >= hold_max
                or expansion_exhausted_flag[i]
            )
            if exit_now:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits