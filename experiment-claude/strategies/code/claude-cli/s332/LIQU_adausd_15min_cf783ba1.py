import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "k_drop": (1.0, 3.5, "float"),
    "close_pos_max": (0.05, 0.35, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "k_target": (0.5, 3.0, "float"),
}

_HOLD_MAX = 24
_EPS = 1e-12


def indicators(df, vol_window, k_drop, close_pos_max, vol_mult, k_target):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1.0
    sd = ret.rolling(vol_window).std()
    sd_prev = sd.shift(1)

    rng = (high - low) + _EPS
    close_pos = (close - low) / rng

    vol_ma = volume.rolling(vol_window).mean()
    vol_ma_prev = vol_ma.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sd"] = sd
    out["sd_prev"] = sd_prev
    out["close_pos"] = close_pos
    out["vol_ma_prev"] = vol_ma_prev
    out["drop_threshold"] = -k_drop * sd_prev
    out["vol_threshold"] = vol_mult * vol_ma_prev
    return out


def generate_signals(df, vol_window, k_drop, close_pos_max, vol_mult, k_target):
    close = df["close"]
    n = len(df)

    ind = indicators(df, vol_window, k_drop, close_pos_max, vol_mult, k_target)
    ret = ind["ret"]
    sd_prev = ind["sd_prev"]
    close_pos = ind["close_pos"]
    volume = df["volume"]
    vol_threshold = ind["vol_threshold"]

    cond_drop = ret <= (-k_drop * sd_prev)
    cond_pos = close_pos <= close_pos_max
    cond_vol = volume >= vol_threshold

    raw_entry = (cond_drop & cond_pos & cond_vol).fillna(False).to_numpy()
    sd_prev_arr = sd_prev.to_numpy()
    close_arr = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_sd = np.nan
    bars_in_trade = 0

    k_stop = 2.0 * k_target

    for t in range(n):
        if in_position:
            bars_in_trade += 1
            price = close_arr[t]
            target_price = entry_price * (1.0 + k_target * entry_sd)
            stop_price = entry_price * (1.0 - k_stop * entry_sd)

            hit_target = price >= target_price
            hit_stop = price <= stop_price
            hit_time = bars_in_trade >= _HOLD_MAX

            if hit_target or hit_stop or hit_time:
                exits[t] = True
                in_position = False
                entry_price = np.nan
                entry_sd = np.nan
                bars_in_trade = 0
            continue

        if raw_entry[t] and not np.isnan(sd_prev_arr[t]) and sd_prev_arr[t] > 0:
            entries[t] = True
            in_position = True
            entry_price = close_arr[t]
            entry_sd = sd_prev_arr[t]
            bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s