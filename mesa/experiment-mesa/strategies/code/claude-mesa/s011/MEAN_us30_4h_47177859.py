import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_level": (3, 12, "int"),
    "depth": (0.15, 0.5, "float"),
    "target": (0.8, 1.4, "float"),
    "hold_max": (4, 11, "int"),
}


def indicators(df, w_level, depth, target, hold_max):
    # Escala y nivel rodantes usando SOLO barras cerradas ANTERIORES a t
    rng = df["high"] - df["low"]
    u = rng.rolling(window=w_level, min_periods=w_level).mean().shift(1)
    level = df["low"].rolling(window=w_level, min_periods=w_level).min().shift(1)
    threshold = level - depth * u

    out = pd.DataFrame(index=df.index)
    out["u"] = u
    out["level"] = level
    out["threshold"] = threshold
    out["hour"] = df.index.hour
    return out


def generate_signals(df, w_level, depth, target, hold_max):
    ind = indicators(df, w_level, depth, target, hold_max)
    u = ind["u"]
    level = ind["level"]
    hour = ind["hour"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    u_arr = u.to_numpy()
    level_arr = level.to_numpy()
    hour_arr = hour.to_numpy()

    in_position = False
    pending_exit = False
    entry_price = None
    u_e = None
    entry_idx = None

    allowed_hours = (16, 20)

    for i in range(n):
        h = hour_arr[i]

        if in_position:
            if pending_exit:
                exits.iloc[i] = True
                in_position = False
                pending_exit = False
                entry_price = None
                u_e = None
                entry_idx = None
                continue

            bars_held = i - entry_idx
            c = close[i]

            hit_target = c >= entry_price + target * u_e
            hit_stop = c <= entry_price - 2.0 * u_e
            hit_hold = bars_held >= hold_max

            if hit_target or hit_stop or hit_hold:
                if h == 0:
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_price = None
                    u_e = None
                    entry_idx = None
        else:
            if h in allowed_hours:
                u_t = u_arr[i]
                level_t = level_arr[i]
                if not np.isnan(u_t) and not np.isnan(level_t) and u_t > 0:
                    if low[i] <= level_t - depth * u_t:
                        entries.iloc[i] = True
                        in_position = True
                        entry_price = close[i]
                        u_e = u_t
                        entry_idx = i

    return entries, exits