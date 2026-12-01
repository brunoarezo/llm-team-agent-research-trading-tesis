import pandas as pd
import numpy as np

PARAM_SPACE = {
    "f": (5, 20, "int"),
    "F": (30, 100, "int"),
    "b": (10, 40, "int"),
    "d": (1.0, 3.0, "float"),
    "x": (5, 40, "int"),
}


def indicators(df, f, F, b, d, x):
    close = df["close"]

    ma_fast = close.rolling(window=f, min_periods=f).mean()
    ma_slow = close.rolling(window=F, min_periods=F).mean()

    ma_b = close.rolling(window=b, min_periods=b).mean()
    std_b = close.rolling(window=b, min_periods=b).std(ddof=0)

    lower_band = ma_b - d * std_b
    stop_band = ma_b - (d + 1.0) * std_b

    trend_ok = ma_fast > ma_slow

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["ma_b"] = ma_b
    out["std_b"] = std_b
    out["lower_band"] = lower_band
    out["stop_band"] = stop_band
    out["trend_ok"] = trend_ok
    return out


def generate_signals(df, f, F, b, d, x):
    close = df["close"]
    ind = indicators(df, f, F, b, d, x)

    ma_fast = ind["ma_fast"]
    ma_slow = ind["ma_slow"]
    ma_b = ind["ma_b"]
    lower_band = ind["lower_band"]
    stop_band = ind["stop_band"]

    valid = ma_fast.notna() & ma_slow.notna() & ma_b.notna() & lower_band.notna()

    trend_ok = ma_fast > ma_slow
    dip_ok = close < lower_band

    raw_entry = trend_ok & dip_ok & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    ma_b_vals = ma_b.values
    stop_vals = stop_band.values
    raw_entry_vals = raw_entry.values

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            price = close_vals[i]
            mb = ma_b_vals[i]
            sb = stop_vals[i]

            hit_target = (not np.isnan(mb)) and price > mb
            hit_stop = (not np.isnan(sb)) and price < sb
            hit_time = bars_in_trade >= x

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits