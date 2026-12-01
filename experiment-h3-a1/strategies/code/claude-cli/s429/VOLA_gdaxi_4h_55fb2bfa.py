import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_win": (5, 40, "int"),
    "rank_win": (80, 600, "int"),
    "p_low": (0.1, 0.45, "float"),
    "decay_bars": (2, 15, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, vol_win, rank_win, p_low, decay_bars, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(window=vol_win, min_periods=vol_win).std()

    def rolling_percentile(x):
        current = x[-1]
        if np.isnan(current):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return (valid <= current).sum() / len(valid)

    p = rv.rolling(window=rank_win, min_periods=max(vol_win, 10)).apply(
        rolling_percentile, raw=True
    )

    rv_decay = rv - rv.shift(decay_bars)

    half_win = max(1, rank_win // 2)
    p_prev_max = p.rolling(window=half_win, min_periods=max(1, half_win // 2)).max()
    # Use only information up to and excluding the current bar for "previous shock" check,
    # so shift by 1 to avoid counting the current bar's own percentile as the "prior peak".
    p_prev_max = p_prev_max.shift(1)

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["percentile"] = p
    out["rv_decay"] = rv_decay
    out["p_prev_max"] = p_prev_max
    return out


def generate_signals(df, vol_win, rank_win, p_low, decay_bars, hold_bars):
    ind = indicators(df, vol_win, rank_win, p_low, decay_bars, hold_bars)
    p = ind["percentile"]
    rv_decay = ind["rv_decay"]
    p_prev_max = ind["p_prev_max"]

    cond_low = p < p_low
    cond_decaying = rv_decay < 0
    cond_prior_shock = p_prev_max > 0.8

    entry_raw = cond_low & cond_decaying & cond_prior_shock
    entry_raw = entry_raw.fillna(False)

    valid = p.notna() & rv_decay.notna() & p_prev_max.notna()
    entry_raw = entry_raw & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    p_vals = p.values
    entry_vals = entry_raw.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            cur_p = p_vals[i]
            exit_signal = False
            if not np.isnan(cur_p) and cur_p > 0.6:
                exit_signal = True
            if bars_in_pos >= hold_bars:
                exit_signal = True
            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits