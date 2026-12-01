import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (4, 14, "int"),
    "depth_min": (0.010, 0.024, "float"),
    "tp_mult": (0.5, 2.0, "float"),
    "hold_max": (6, 18, "int"),
}


def indicators(df, m, depth_min, tp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hi_m = high.rolling(window=m, min_periods=m).max()
    lo_m = low.rolling(window=m, min_periods=m).min()
    rango_m = hi_m - lo_m

    depth = (hi_m - close) / hi_m

    pos_in_range = (close - lo_m) / rango_m.replace(0, np.nan)

    sma200 = close.rolling(window=200, min_periods=200).mean()

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    hour = df.index.hour
    is_not_midnight = pd.Series(hour != 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["hi_m"] = hi_m
    out["lo_m"] = lo_m
    out["rango_m"] = rango_m
    out["depth"] = depth
    out["pos_in_range"] = pos_in_range
    out["sma200"] = sma200
    out["atr14"] = atr14
    out["is_not_midnight"] = is_not_midnight
    return out


def generate_signals(df, m, depth_min, tp_mult, hold_max):
    ind = indicators(df, m, depth_min, tp_mult, hold_max)
    close = df["close"]

    depth = ind["depth"]
    rango_m = ind["rango_m"]
    pos_in_range = ind["pos_in_range"]
    sma200 = ind["sma200"]
    atr14 = ind["atr14"]
    is_not_midnight = ind["is_not_midnight"]

    valid = (
        depth.notna()
        & rango_m.notna()
        & pos_in_range.notna()
        & sma200.notna()
        & atr14.notna()
    )

    entry_cond = (
        is_not_midnight
        & valid
        & (depth >= depth_min)
        & (pos_in_range <= 0.15)
        & (close > sma200)
        & (rango_m > 0)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    atr_vals = atr14.values
    entry_cond_vals = entry_cond.values
    not_midnight_vals = is_not_midnight.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            if not_midnight_vals[i]:
                target = entry_price + tp_mult * entry_atr
                stop = entry_price - 0.5 * tp_mult * entry_atr
                price_i = close_vals[i]

                hit_target = price_i >= target
                hit_stop = price_i <= stop

                bars_held += 1
                time_exit = bars_held >= hold_max

                if hit_target or hit_stop or time_exit:
                    exits[i] = True
                    in_position = False
                    entry_price = np.nan
                    entry_atr = np.nan
                    bars_held = 0
        else:
            if entry_cond_vals[i]:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits