import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (4, 18, "int"),
    "depth_min": (0.005, 0.02, "float"),
    "tgt_k": (0.4, 1.2, "float"),
    "hold_max": (4, 20, "int"),
}


def indicators(df, m, depth_min, tgt_k, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hi_m = high.rolling(window=m, min_periods=m).max()
    lo_m = low.rolling(window=m, min_periods=m).min()
    rango_m = hi_m - lo_m
    depth = (hi_m - close) / hi_m
    pos_in_range = (close - lo_m) / rango_m
    sma200 = close.rolling(window=200, min_periods=200).mean()

    out = pd.DataFrame(index=df.index)
    out["hi_m"] = hi_m
    out["lo_m"] = lo_m
    out["rango_m"] = rango_m
    out["depth"] = depth
    out["pos_in_range"] = pos_in_range
    out["sma200"] = sma200
    return out


def generate_signals(df, m, depth_min, tgt_k, hold_max):
    close = df["close"]
    ind = indicators(df, m, depth_min, tgt_k, hold_max)

    hi_m = ind["hi_m"]
    lo_m = ind["lo_m"]
    rango_m = ind["rango_m"]
    depth = ind["depth"]
    sma200 = ind["sma200"]

    is_midnight = df.index.hour == 0

    valid = rango_m > 0
    cond_depth = depth >= depth_min
    cond_bottom = close <= (lo_m + 0.15 * rango_m)
    cond_trend = close > sma200
    cond_time = ~pd.Series(is_midnight, index=df.index)

    entry_cond = (
        cond_depth
        & cond_bottom
        & cond_trend
        & valid
        & cond_time
    ).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond_arr = entry_cond.to_numpy()
    close_arr = close.to_numpy()
    depth_arr = depth.to_numpy()
    is_midnight_arr = np.asarray(is_midnight)

    in_position = False
    entry_price = 0.0
    entry_depth = 0.0
    bars_held = 0
    pending_exit = False

    for i in range(n):
        operable = not is_midnight_arr[i]

        if in_position:
            if operable:
                bars_held += 1

                target_price = entry_price * (1.0 + tgt_k * entry_depth)
                stop_price = entry_price * (1.0 - 0.5 * tgt_k * entry_depth)

                hit_target = close_arr[i] >= target_price
                hit_stop = close_arr[i] <= stop_price
                hit_time = bars_held >= hold_max

                if hit_target or hit_stop or hit_time:
                    exits[i] = True
                    in_position = False
                    bars_held = 0
            # if not operable, defer exit check to next operable bar
            continue

        if operable and entry_cond_arr[i]:
            entries[i] = True
            in_position = True
            entry_price = close_arr[i]
            entry_depth = depth_arr[i]
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits