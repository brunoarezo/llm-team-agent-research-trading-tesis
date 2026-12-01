import numpy as np
import pandas as pd

PARAM_SPACE = {
    "fast_len": (5, 120, "int"),
    "slow_len": (50, 800, "int"),
    "entry_mult": (0.0, 1.5, "float"),
    "exit_mult": (0.25, 3.0, "float"),
    "max_hold": (10, 400, "int"),
}


def indicators(df_a, df_b, fast_len, slow_len, entry_mult, exit_mult, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.union(close_b.index).sort_values()
    close_a = close_a.reindex(idx).ffill()
    close_b = close_b.reindex(idx).ffill()

    spread = np.log(close_a) - np.log(close_b)

    sma_fast = spread.rolling(window=fast_len, min_periods=fast_len).mean()
    sma_slow = spread.rolling(window=slow_len, min_periods=slow_len).mean()
    std_slow = spread.rolling(window=slow_len, min_periods=slow_len).std(ddof=0)

    dist_from_slow = spread - sma_slow
    abs_dist_std = dist_from_slow.abs() / std_slow.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "std_slow": std_slow,
            "dist_from_slow": dist_from_slow,
            "abs_dist_std": abs_dist_std,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, fast_len, slow_len, entry_mult, exit_mult, max_hold):
    ind = indicators(df_a, df_b, fast_len, slow_len, entry_mult, exit_mult, max_hold)

    spread = ind["spread"]
    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    std_slow = ind["std_slow"]

    n = len(ind)
    idx = ind.index

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    spread_v = spread.values
    sma_fast_v = sma_fast.values
    sma_slow_v = sma_slow.values
    std_slow_v = std_slow.values

    valid = (
        ~np.isnan(spread_v)
        & ~np.isnan(sma_fast_v)
        & ~np.isnan(sma_slow_v)
        & ~np.isnan(std_slow_v)
    )

    # raw directional condition on the spread (no look-ahead: uses bar t only)
    uptrend = sma_fast_v > sma_slow_v
    downtrend = sma_fast_v < sma_slow_v

    above_fast = spread_v > sma_fast_v
    below_fast = spread_v < sma_fast_v

    dist = np.abs(spread_v - sma_slow_v)
    # std_slow can be 0 -> treat threshold as unmet (no spurious signal)
    with np.errstate(invalid="ignore", divide="ignore"):
        far_enough = np.where(std_slow_v > 0, dist > entry_mult * std_slow_v, False)
    if entry_mult == 0.0:
        far_enough = np.ones(n, dtype=bool)

    raw_long_cond = valid & above_fast & uptrend & far_enough
    raw_short_cond = valid & below_fast & downtrend & far_enough

    state = 0  # 0 flat, 1 long spread, -1 short spread
    entry_i = -1
    best_level = np.nan

    for t in range(n):
        if not valid[t]:
            if state == 1:
                exits_long[t] = True
                state = 0
            elif state == -1:
                exits_short[t] = True
                state = 0
            continue

        if state == 1:
            # track best (max) spread level reached since entry
            if np.isnan(best_level) or spread_v[t] > best_level:
                best_level = spread_v[t]

            crossed_against = spread_v[t] < sma_fast_v[t]
            held_too_long = (t - entry_i) >= max_hold
            retreated = (best_level - spread_v[t]) > exit_mult * std_slow_v[t]

            if crossed_against or held_too_long or retreated:
                exits_long[t] = True
                state = 0

        elif state == -1:
            # track best (min) spread level reached since entry
            if np.isnan(best_level) or spread_v[t] < best_level:
                best_level = spread_v[t]

            crossed_against = spread_v[t] > sma_fast_v[t]
            held_too_long = (t - entry_i) >= max_hold
            retreated = (spread_v[t] - best_level) > exit_mult * std_slow_v[t]

            if crossed_against or held_too_long or retreated:
                exits_short[t] = True
                state = 0

        if state == 0:
            if raw_long_cond[t]:
                entries_long[t] = True
                state = 1
                entry_i = t
                best_level = spread_v[t]
            elif raw_short_cond[t]:
                entries_short[t] = True
                state = -1
                entry_i = t
                best_level = spread_v[t]

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short