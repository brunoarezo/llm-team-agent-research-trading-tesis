import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (10, 50, "int"),
    "decil_pct": (0.05, 0.30, "float"),
    "mult_v": (1.0, 3.0, "float"),
    "k_atr": (1.0, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, rango_n, decil_pct, mult_v, k_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    roll_low = low.rolling(window=rango_n, min_periods=rango_n).min()
    roll_high = high.rolling(window=rango_n, min_periods=rango_n).max()
    roll_range = roll_high - roll_low
    threshold = roll_low + decil_pct * roll_range
    mid_range = roll_low + 0.5 * roll_range

    vol_ma = volume.rolling(window=rango_n, min_periods=rango_n).mean()
    vol_ratio = volume / vol_ma

    bar_return_pct = (close - open_) / open_

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["roll_low"] = roll_low
    out["roll_high"] = roll_high
    out["roll_range"] = roll_range
    out["threshold"] = threshold
    out["mid_range"] = mid_range
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["bar_return_pct"] = bar_return_pct
    out["atr"] = atr
    return out


def generate_signals(df, rango_n, decil_pct, mult_v, k_atr, hold_max):
    ind = indicators(df, rango_n, decil_pct, mult_v, k_atr, hold_max)
    close = df["close"]
    n = len(df)

    cond_entry = (
        (close < ind["threshold"])
        & (ind["vol_ratio"] > mult_v)
        & (ind["bar_return_pct"] < 0)
    ).fillna(False)

    close_vals = close.to_numpy(copy=True)
    mid_vals = ind["mid_range"].to_numpy(copy=True)
    atr_vals = ind["atr"].to_numpy(copy=True)
    cond_vals = cond_entry.to_numpy(copy=True)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if cond_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0
                entries_arr[i] = True
        else:
            bars_in_trade += 1
            price = close_vals[i]

            atr_i = atr_vals[i]
            stop_price = entry_price - k_atr * atr_i if not np.isnan(atr_i) else -np.inf

            mid_i = mid_vals[i]
            take_level = mid_i if not np.isnan(mid_i) else np.inf

            hit_take = price > take_level
            hit_stop = price < stop_price
            hit_time = bars_in_trade >= hold_max

            if hit_take or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = 0.0
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits