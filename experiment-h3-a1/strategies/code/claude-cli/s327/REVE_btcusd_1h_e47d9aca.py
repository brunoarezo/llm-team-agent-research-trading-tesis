import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (48, 240, "int"),
    "n_caida": (4, 24, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_max": (6, 48, "int"),
    "pos_close_pct": (0.15, 0.5, "float"),
}


def indicators(df, n_vol, n_caida, k, hold_max, pos_close_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close / close.shift(1) - 1
    sigma = ret.rolling(n_vol).std()

    cum_ret = close / close.shift(n_caida) - 1
    threshold = -k * sigma * np.sqrt(n_caida)

    rng = high - low
    rng_safe = rng.replace(0, np.nan)
    close_pos_in_range = (close - low) / rng_safe

    is_weekend = df.index.dayofweek.isin([5, 6])

    prior_high = high.shift(1).rolling(n_caida).max()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["cum_ret"] = cum_ret
    out["threshold"] = threshold
    out["close_pos_in_range"] = close_pos_in_range
    out["is_weekend"] = is_weekend.astype(float)
    out["prior_high"] = prior_high
    return out


def generate_signals(df, n_vol, n_caida, k, hold_max, pos_close_pct):
    ind = indicators(df, n_vol, n_caida, k, hold_max, pos_close_pct)

    cond_weekend = ind["is_weekend"] > 0
    cond_drop = ind["cum_ret"] < ind["threshold"]
    cond_weak_close = ind["close_pos_in_range"] <= pos_close_pct

    raw_entry = (cond_weekend & cond_drop & cond_weak_close).fillna(False)

    n = len(df)
    close = df["close"].values
    prior_high = ind["prior_high"].values
    raw_entry_arr = raw_entry.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_high = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i] and not np.isnan(prior_high[i]):
                entries[i] = True
                in_position = True
                entry_idx = i
                target_high = prior_high[i]
        else:
            bars_held = i - entry_idx
            hit_target = close[i] > target_high
            timed_out = bars_held >= hold_max
            if hit_target or timed_out:
                exits[i] = True
                in_position = False
                entry_idx = -1
                target_high = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits