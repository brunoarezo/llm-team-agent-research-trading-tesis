import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_level": (3, 9, "int"),
    "depth": (0.2, 0.65, "float"),
    "target": (0.8, 1.5, "float"),
    "hold_max": (3, 9, "int"),
}


def indicators(df, w_level, depth, target, hold_max):
    high = df["high"]
    low = df["low"]

    bar_range = high - low
    u = bar_range.rolling(window=w_level, min_periods=w_level).mean().shift(1)
    level = low.rolling(window=w_level, min_periods=w_level).min().shift(1)

    broker_hour = df.index.hour
    is_spot_bar = pd.Series(
        np.isin(broker_hour, [16, 20]), index=df.index
    )

    threshold = level - depth * u
    breach = (u > 0) & (low <= threshold)

    out = pd.DataFrame(index=df.index)
    out["u"] = u
    out["level"] = level
    out["threshold"] = threshold
    out["is_spot_bar"] = is_spot_bar.astype(float)
    out["breach"] = breach.astype(float)
    return out


def generate_signals(df, w_level, depth, target, hold_max):
    close = df["close"]
    low = df["low"]
    high = df["high"]
    n = len(df)

    bar_range = high - low
    u = bar_range.rolling(window=w_level, min_periods=w_level).mean().shift(1)
    level = low.rolling(window=w_level, min_periods=w_level).min().shift(1)

    broker_hour = df.index.hour
    is_spot_bar = np.isin(broker_hour, [16, 20])

    threshold = level - depth * u
    valid = (u.notna()) & (u > 0)
    breach = valid & (low <= threshold)

    raw_entry = (breach & is_spot_bar).to_numpy()

    u_vals = u.to_numpy()
    close_vals = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    u_entry = np.nan
    bars_held = 0

    for t in range(n):
        if in_position:
            bars_held += 1
            c = close_vals[t]
            hit_target = c >= entry_price + target * u_entry
            hit_stop = c <= entry_price - 2.5 * u_entry
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits[t] = True
                in_position = False
                entry_price = np.nan
                u_entry = np.nan
                bars_held = 0
            continue

        if raw_entry[t]:
            entries[t] = True
            in_position = True
            entry_price = close_vals[t]
            u_entry = u_vals[t]
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits