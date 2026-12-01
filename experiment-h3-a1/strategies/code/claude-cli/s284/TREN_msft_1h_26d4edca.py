import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (10, 60, "int"),
    "pull_n": (2, 8, "int"),
    "pull_bars": (2, 5, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, trend_n, pull_n, pull_bars, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    trend_sma = close.rolling(trend_n).mean()
    trend_sma_ref = trend_sma.shift(trend_n)
    trend_rising = trend_sma > trend_sma_ref
    above_trend = close > trend_sma

    # retroceso: caida consecutiva de pull_bars barras
    down_bar = close < close.shift(1)
    consec_down = down_bar.rolling(pull_bars).sum() == pull_bars

    # o bien close actual <= minimo de low de las pull_n barras previas
    prior_low_min = low.shift(1).rolling(pull_n).min()
    pullback_break = close <= prior_low_min

    pullback_cond = consec_down | pullback_break

    # nivel de recuperacion: maximo de high de las pull_n barras previas
    prior_high_max = high.shift(1).rolling(pull_n).max()

    out = pd.DataFrame(index=df.index)
    out["trend_sma"] = trend_sma
    out["trend_sma_ref"] = trend_sma_ref
    out["trend_rising"] = trend_rising.astype(float)
    out["above_trend"] = above_trend.astype(float)
    out["consec_down"] = consec_down.astype(float)
    out["pullback_break"] = pullback_break.astype(float)
    out["pullback_cond"] = pullback_cond.astype(float)
    out["prior_high_max"] = prior_high_max
    out["prior_low_min"] = prior_low_min

    return out


def generate_signals(df, trend_n, pull_n, pull_bars, hold_max):
    close = df["close"]
    ind = indicators(df, trend_n, pull_n, pull_bars, hold_max)

    trend_ok = (ind["trend_rising"] == 1.0) & (ind["above_trend"] == 1.0)
    pullback_ok = ind["pullback_cond"] == 1.0

    entries = trend_ok & pullback_ok
    entries = entries.fillna(False)

    exit_recover = pd.Series(False, index=df.index)
    exit_invalid = pd.Series(False, index=df.index)
    exit_timeout = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    close_vals = close.to_numpy()
    trend_sma_vals = ind["trend_sma"].to_numpy()
    recover_level_vals = ind["prior_high_max"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    active_until = -1  # avoid overlapping entries while a position is open

    for idx in entry_idx:
        if idx <= active_until:
            continue
        recover_level = recover_level_vals[idx]
        end = min(idx + hold_max, n - 1)
        exit_pos = None
        for j in range(idx + 1, end + 1):
            cj = close_vals[j]
            if np.isnan(cj):
                continue
            recovered = (not np.isnan(recover_level)) and (cj >= recover_level)
            invalidated = (not np.isnan(trend_sma_vals[j])) and (cj < trend_sma_vals[j])
            if recovered or invalidated:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = end
        exits_arr[exit_pos] = True
        active_until = exit_pos

    # keep only entries that actually start a new (non-overlapping) trade
    valid_entries = np.zeros(n, dtype=bool)
    active_until = -1
    for idx in entry_idx:
        if idx <= active_until:
            continue
        valid_entries[idx] = True
        end = min(idx + hold_max, n - 1)
        exit_pos = None
        for j in range(idx + 1, end + 1):
            cj = close_vals[j]
            if np.isnan(cj):
                continue
            recover_level = recover_level_vals[idx]
            recovered = (not np.isnan(recover_level)) and (cj >= recover_level)
            invalidated = (not np.isnan(trend_sma_vals[j])) and (cj < trend_sma_vals[j])
            if recovered or invalidated:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = end
        active_until = exit_pos

    entries_final = pd.Series(valid_entries, index=df.index)
    exits_final = pd.Series(exits_arr, index=df.index)

    return entries_final, exits_final