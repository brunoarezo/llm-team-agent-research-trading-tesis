import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_level": (3, 10, "int"),
    "depth": (0.2, 0.6, "float"),
    "target": (0.8, 1.5, "float"),
    "hold_max": (3, 9, "int"),
}


def indicators(df, w_level, depth, target, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    range_hl = high - low
    # u_t: media de (high-low) sobre las w_level barras cerradas anteriores a t
    u = range_hl.rolling(window=w_level, min_periods=w_level).mean().shift(1)
    # level_t: minimo de low sobre esas mismas w_level barras anteriores
    level = low.rolling(window=w_level, min_periods=w_level).mean().shift(1) * 0.0  # placeholder, reemplazado abajo
    level = low.rolling(window=w_level, min_periods=w_level).min().shift(1)

    broker_hour = df.index.hour
    is_quote_bar = (broker_hour == 16) | (broker_hour == 20)

    threshold = level - depth * u

    out = pd.DataFrame(index=df.index)
    out["u"] = u
    out["level"] = level
    out["threshold"] = threshold
    out["is_quote_bar"] = is_quote_bar.astype(float)
    out["low"] = low
    out["close"] = close
    return out


def generate_signals(df, w_level, depth, target, hold_max):
    ind = indicators(df, w_level, depth, target, hold_max)
    u = ind["u"]
    threshold = ind["threshold"]
    is_quote_bar = ind["is_quote_bar"] == 1.0
    low = df["low"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid_u = u.notna() & (u > 0)
    raw_signal = valid_u & (low <= threshold) & is_quote_bar

    in_position = False
    entry_price = 0.0
    u_e = 0.0
    bars_held = 0

    raw_signal_arr = raw_signal.values
    close_arr = close.values
    u_arr = u.values

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_arr[i]
            hit_target = c >= entry_price + target * u_e
            hit_stop = c <= entry_price - 2.5 * u_e
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = 0.0
                u_e = 0.0
                bars_held = 0
        else:
            if raw_signal_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_arr[i]
                u_e = u_arr[i]
                bars_held = 0

    return entries, exits