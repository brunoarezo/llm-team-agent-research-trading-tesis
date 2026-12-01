import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_vol": (10, 60, "int"),
    "k_sigma": (1.5, 3.5, "float"),
    "rango_mult": (1.2, 3.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, ventana_vol, k_sigma, rango_mult, vol_mult, hold_max):
    ret = (df["close"] / df["open"] - 1.0)
    rng = (df["high"] - df["low"])

    ret_std = ret.rolling(ventana_vol, min_periods=ventana_vol).std()
    ret_std_prev = ret_std.shift(1)

    rng_mean = rng.rolling(ventana_vol, min_periods=ventana_vol).mean()
    rng_mean_prev = rng_mean.shift(1)

    vol_mean = df["volume"].rolling(ventana_vol, min_periods=ventana_vol).mean()
    vol_mean_prev = vol_mean.shift(1)

    denom = (df["high"] - df["low"]).replace(0.0, np.nan)
    close_pos = (df["close"] - df["low"]) / denom

    midpoint = (df["high"] + df["low"]) / 2.0

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std_prev"] = ret_std_prev
    out["rng"] = rng
    out["rng_mean_prev"] = rng_mean_prev
    out["vol_mean_prev"] = vol_mean_prev
    out["close_pos"] = close_pos
    out["midpoint"] = midpoint
    out["low"] = df["low"]

    cond_ret = ret < (-k_sigma * ret_std_prev)
    cond_rng = rng > (rango_mult * rng_mean_prev)
    cond_vol = df["volume"] > (vol_mult * vol_mean_prev)
    cond_close = close_pos < (1.0 / 3.0)

    displacement = cond_ret & cond_rng & cond_vol & cond_close
    displacement = displacement.fillna(False)

    out["displacement"] = displacement

    return out


def generate_signals(df, ventana_vol, k_sigma, rango_mult, vol_mult, hold_max):
    ind = indicators(df, ventana_vol, k_sigma, rango_mult, vol_mult, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    displacement = ind["displacement"].to_numpy()
    midpoint = ind["midpoint"].to_numpy()
    low_disp = ind["low"].to_numpy()
    close_arr = df["close"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_mid = np.nan
    stop_low = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            # check for entry trigger from previous bar's displacement
            if i > 0 and displacement[i - 1]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                target_mid = midpoint[i - 1]
                stop_low = low_disp[i - 1]
                bars_held = 0
        else:
            bars_held += 1
            c = close_arr[i]
            exit_now = False
            if not np.isnan(target_mid) and c >= target_mid:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif not np.isnan(stop_low) and c < stop_low:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                target_mid = np.nan
                stop_low = np.nan
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index, dtype=bool)
    exits = pd.Series(exits_arr, index=df.index, dtype=bool)

    return entries, exits