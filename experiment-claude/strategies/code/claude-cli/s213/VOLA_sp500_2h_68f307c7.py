import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 40, "int"),
    "shock_sd": (1.5, 4.0, "float"),
    "sma_long": (50, 250, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, vol_n, shock_sd, sma_long, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    ret_prev = ret.shift(1)

    vol_std = ret.rolling(vol_n).std()
    vol_std_prev = vol_std.shift(1)

    shock_flag = (ret_prev < -shock_sd * vol_std_prev).astype(float)

    rng = (high - low)
    rng_mean = rng.rolling(vol_n).mean()
    rng_mean_prev = rng_mean.shift(1)
    current_rng = rng
    contained_range = (current_rng < rng_mean_prev).astype(float)

    rng_position = (close - low) / (high - low).replace(0, np.nan)

    sma = close.rolling(sma_long).mean()

    close_before_shock = close.shift(2)

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_prev
    out["vol_std_prev"] = vol_std_prev
    out["shock_flag"] = shock_flag
    out["current_rng"] = current_rng
    out["rng_mean_prev"] = rng_mean_prev
    out["contained_range"] = contained_range
    out["rng_position"] = rng_position
    out["sma_long"] = sma
    out["close_before_shock"] = close_before_shock
    return out


def generate_signals(df, vol_n, shock_sd, sma_long, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    ret_prev = ret.shift(1)

    vol_std = ret.rolling(vol_n).std()
    vol_std_prev = vol_std.shift(1)

    shock_cond = ret_prev < (-shock_sd * vol_std_prev)

    rng = (high - low)
    rng_mean_prev = rng.rolling(vol_n).mean().shift(1)
    stabilization_cond = rng < rng_mean_prev

    rng_position = (close - low) / (high - low).replace(0, np.nan)
    upper_half_cond = rng_position > 0.5

    sma = close.rolling(sma_long).mean()
    trend_cond = close > sma

    entries = shock_cond & stabilization_cond & upper_half_cond & trend_cond
    entries = entries.fillna(False)

    close_before_shock = close.shift(2)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price_ref = np.nan
    bars_held = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ref_arr = close_before_shock.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            recovered = (not np.isnan(entry_price_ref)) and (close_arr[i] > entry_price_ref)
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_price_ref = np.nan
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                entry_price_ref = ref_arr[i]
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits