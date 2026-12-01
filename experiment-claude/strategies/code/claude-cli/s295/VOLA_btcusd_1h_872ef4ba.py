import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (5, 30, "int"),
    "exp_mult": (1.5, 4.0, "float"),
    "cierre_frac": (0.5, 0.9, "float"),
    "tp_atr": (0.5, 3.0, "float"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, rango_n, exp_mult, cierre_frac, tp_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    bar_range = high - low
    avg_range = bar_range.rolling(rango_n, min_periods=rango_n).mean()

    bar_return = close - open_

    denom = bar_range.replace(0.0, np.nan)
    close_pos = (close - low) / denom

    range_expansion = bar_range / avg_range.replace(0.0, np.nan)

    atr = bar_range.rolling(rango_n, min_periods=rango_n).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_expansion"] = range_expansion
    out["bar_return"] = bar_return
    out["close_pos"] = close_pos
    out["atr"] = atr
    return out


def generate_signals(df, rango_n, exp_mult, cierre_frac, tp_atr, hold_max):
    ind = indicators(df, rango_n, exp_mult, cierre_frac, tp_atr, hold_max)

    raw_entry = (
        (ind["range_expansion"] > exp_mult)
        & (ind["bar_return"] < 0)
        & (ind["close_pos"] > cierre_frac)
    )
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_signal = raw_entry.shift(1).fillna(False)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    open_ = df["open"].values
    atr = ind["atr"].values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    target_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = high[i] >= target_price
            hit_time = bars_held >= hold_max
            if hit_target or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                target_price = np.nan
                bars_held = 0
            continue

        if entry_signal.values[i] and not np.isnan(atr[i - 1] if i > 0 else np.nan):
            entries_arr[i] = True
            in_position = True
            entry_price = open_[i]
            atr_ref = atr[i - 1] if i > 0 else np.nan
            target_price = entry_price + tp_atr * atr_ref
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits