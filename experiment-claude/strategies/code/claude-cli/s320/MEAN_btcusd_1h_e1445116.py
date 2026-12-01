import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "n_tend": (20, 200, "int"),
    "hold_bars": (3, 48, "int"),
    "stop_pct": (0.01, 0.10, "float"),
}


def indicators(df, n_vol, k_sigma, n_tend, hold_bars, stop_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    r = close.pct_change()
    sigma = r.rolling(n_vol).std().shift(1)
    threshold = -k_sigma * sigma

    rng = (high - low) / close
    rng_median = rng.rolling(n_vol).median().shift(1)

    ma_tend = close.rolling(n_tend).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = r
    out["sigma"] = sigma
    out["drop_threshold"] = threshold
    out["range_pct"] = rng
    out["range_median"] = rng_median
    out["ma_tend"] = ma_tend
    return out


def generate_signals(df, n_vol, k_sigma, n_tend, hold_bars, stop_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    r = close.pct_change()
    sigma = r.rolling(n_vol).std().shift(1)

    rng = (high - low) / close
    rng_median = rng.rolling(n_vol).median().shift(1)

    ma_tend = close.rolling(n_tend).mean()

    crash_cond = r < (-k_sigma * sigma)
    range_cond = rng > rng_median
    trend_cond = close > ma_tend

    entries = (crash_cond & range_cond & trend_cond).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    prev_close_before_drop = close.shift(1).values  # close de la barra anterior a la caída
    entry_idx = np.where(entries.values)[0]

    in_position = False
    exit_at = -1
    entry_price = np.nan
    recovery_level = np.nan
    entry_i = -1

    for i in range(n):
        if in_position:
            c = close_vals[i]
            hit_recovery = c > recovery_level
            hit_hold = (i - entry_i) >= hold_bars
            hit_stop = c < entry_price * (1 - stop_pct)
            if hit_recovery or hit_hold or hit_stop:
                exits.iloc[i] = True
                in_position = False
        if not in_position and entries.iloc[i]:
            in_position = True
            entry_i = i
            entry_price = close_vals[i]
            recovery_level = prev_close_before_drop[i]

    return entries, exits