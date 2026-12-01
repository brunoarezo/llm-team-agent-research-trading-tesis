import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_level": (3, 12, "int"),
    "depth": (0.1, 0.7, "float"),
    "target": (0.5, 1.8, "float"),
    "hold_max": (2, 10, "int"),
}


def _broker_hour(df):
    return pd.Series(df.index, index=df.index).apply(lambda ts: ts.hour)


def indicators(df, w_level, depth, target, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    range_hl = (high - low)
    # media de (high-low) sobre las w_level barras CERRADAS anteriores a t
    u = range_hl.shift(1).rolling(window=w_level, min_periods=w_level).mean()
    # minimo de low sobre esas mismas w_level barras cerradas anteriores
    level = low.shift(1).rolling(window=w_level, min_periods=w_level).min()

    threshold = level - depth * u

    hour = _broker_hour(df)
    is_settlement_hour = hour.isin([16, 20])

    out = pd.DataFrame(index=df.index)
    out["u"] = u
    out["level"] = level
    out["threshold"] = threshold
    out["hour"] = hour
    out["is_settlement_hour"] = is_settlement_hour
    out["low"] = low
    out["close"] = close
    return out


def generate_signals(df, w_level, depth, target, hold_max):
    ind = indicators(df, w_level, depth, target, hold_max)

    u = ind["u"]
    threshold = ind["threshold"]
    is_settlement_hour = ind["is_settlement_hour"]
    low = df["low"]
    close = df["close"]

    valid = u.notna() & (u > 0)
    raw_signal = valid & is_settlement_hour & (low <= threshold)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = None
    u_e = None
    bars_held = 0

    close_vals = close.values
    u_vals = u.values
    raw_signal_vals = raw_signal.values

    for i in range(n):
        if not in_position:
            if raw_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                u_e = u_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            c = close_vals[i]
            hit_target = c >= entry_price + target * u_e
            hit_stop = c <= entry_price - 2.0 * u_e
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                u_e = None
                bars_held = 0

    return entries, exits