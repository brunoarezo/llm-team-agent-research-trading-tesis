import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_len": (10, 60, "int"),
    "vol_len": (60, 240, "int"),
    "k_sigma": (0.5, 1.5, "float"),
    "max_hold": (30, 90, "int"),
}


def indicators(df_a, df_b, mom_len, vol_len, k_sigma, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    spread_mean = spread.rolling(mom_len).mean()
    delta_spread = spread.diff()
    sigma_s = delta_spread.rolling(vol_len).std()

    momentum = spread - spread.shift(mom_len)
    threshold = k_sigma * sigma_s * math.sqrt(mom_len)

    cheap = (momentum > threshold) & (spread > spread_mean)
    expensive = (momentum < -threshold) & (spread < spread_mean)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "sigma_s": sigma_s,
            "momentum": momentum,
            "threshold": threshold,
            "cheap": cheap,
            "expensive": expensive,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, mom_len, vol_len, k_sigma, max_hold):
    ind = indicators(df_a, df_b, mom_len, vol_len, k_sigma, max_hold)
    n = len(ind)

    momentum = ind["momentum"]
    cheap = ind["cheap"].fillna(False)
    expensive = ind["expensive"].fillna(False)

    # Use data up to previous bar only
    cheap_prev = cheap.shift(1).fillna(False)
    expensive_prev = expensive.shift(1).fillna(False)
    momentum_prev = momentum.shift(1)

    entries_long = pd.Series(False, index=ind.index)
    exits_long = pd.Series(False, index=ind.index)
    entries_short = pd.Series(False, index=ind.index)
    exits_short = pd.Series(False, index=ind.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    cheap_arr = cheap_prev.values
    expensive_arr = expensive_prev.values
    mom_arr = momentum_prev.values

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        m = mom_arr[i]
        valid_m = not pd.isna(m)

        if position == 1:
            bars_in_pos += 1
            lost_sign = valid_m and m <= 0
            timed_out = bars_in_pos >= max_hold
            if lost_sign or timed_out:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            lost_sign = valid_m and m >= 0
            timed_out = bars_in_pos >= max_hold
            if lost_sign or timed_out:
                xs[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if cheap_arr[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_arr[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(el, index=ind.index)
    exits_long = pd.Series(xl, index=ind.index)
    entries_short = pd.Series(es, index=ind.index)
    exits_short = pd.Series(xs, index=ind.index)

    return entries_long, exits_long, entries_short, exits_short