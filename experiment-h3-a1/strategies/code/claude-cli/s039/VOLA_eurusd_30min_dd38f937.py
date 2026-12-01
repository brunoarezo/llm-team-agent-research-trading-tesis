import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (1.5, 5.0, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_k": (0.2, 2.0, "float"),
}


def indicators(df, atr_n, k, hold_bars, stop_k):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_avg = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    is_shock = tr > (k * atr_avg)
    is_bearish = close < open_
    shock_bar = is_shock & is_bearish

    shock_bar_prev = shock_bar.shift(1).fillna(False).astype(bool)
    no_continuation = low >= low.shift(1)

    confirm_bar = shock_bar_prev & no_continuation

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_avg"] = atr_avg
    out["is_shock"] = is_shock.astype(float)
    out["shock_bar"] = shock_bar.astype(float)
    out["confirm_bar"] = confirm_bar.astype(float)
    out["shock_low"] = low.shift(1)
    out["shock_high"] = high.shift(1)
    out["shock_mid"] = (low.shift(1) + high.shift(1)) / 2.0
    return out


def generate_signals(df, atr_n, k, hold_bars, stop_k):
    ind = indicators(df, atr_n, k, hold_bars, stop_k)
    close = df["close"]
    low = df["low"]

    confirm_bar = ind["confirm_bar"].astype(bool)
    shock_mid = ind["shock_mid"]
    shock_low = ind["shock_low"]
    atr_avg = ind["atr_avg"]

    entries = confirm_bar.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_mid = np.nan
    stop_level = np.nan

    entries_arr = entries.values
    close_arr = close.values
    low_arr = low.values
    shock_mid_arr = shock_mid.values
    shock_low_arr = shock_low.values
    atr_avg_arr = atr_avg.values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] >= target_mid if not math.isnan(target_mid) else False
            hit_stop = low_arr[i] <= stop_level if not math.isnan(stop_level) else False
            hit_time = bars_held >= hold_bars

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                target_mid = np.nan
                stop_level = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            target_mid = shock_mid_arr[i]
            sl = shock_low_arr[i]
            aavg = atr_avg_arr[i]
            if not math.isnan(sl) and not math.isnan(aavg):
                stop_level = sl - stop_k * aavg
            else:
                stop_level = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits