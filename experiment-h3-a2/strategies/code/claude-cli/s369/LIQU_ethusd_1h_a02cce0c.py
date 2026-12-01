import pandas as pd
import numpy as np

PARAM_SPACE = {
    "window": (20, 80, "int"),
    "rango_mult": (1.2, 2.5, "float"),
    "tercio": (0.2, 0.45, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, window, rango_mult, tercio, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    rng_median = rng.rolling(window=window, min_periods=window).median()

    # posicion del cierre dentro de su propio rango (0 = low, 1 = high)
    denom = rng.replace(0.0, np.nan)
    close_pos = (close - low) / denom

    rng_prev = rng.shift(1)
    rng_median_prev = rng_median.shift(1)
    close_pos_prev = close_pos.shift(1)
    vol_prev = volume.shift(1)
    vol_prev2 = volume.shift(2)
    close_prev = close.shift(1)
    close_prev2 = close.shift(2)

    rango_expandido = rng_prev / rng_median_prev

    out = pd.DataFrame(index=df.index)
    out["rng_prev"] = rng_prev
    out["rng_median_prev"] = rng_median_prev
    out["rango_expandido"] = rango_expandido
    out["close_pos_prev"] = close_pos_prev
    out["vol_prev"] = vol_prev
    out["vol_prev2"] = vol_prev2
    out["close_prev"] = close_prev
    out["close_prev2"] = close_prev2
    return out


def generate_signals(df, window, rango_mult, tercio, hold_max):
    ind = indicators(df, window, rango_mult, tercio, hold_max)

    cond_rango = ind["rango_expandido"] >= rango_mult
    cond_tercio = ind["close_pos_prev"] <= tercio
    cond_tics_decae = ind["vol_prev"] < ind["vol_prev2"]
    cond_bajando = ind["close_prev"] < ind["close_prev2"]

    entries_raw = cond_rango & cond_tercio & cond_tics_decae & cond_bajando
    entries_raw = entries_raw.fillna(False)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    mid_signal = (high.shift(1) + low.shift(1)) / 2.0

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entry_mid = np.nan

    entries_arr = entries_raw.values
    close_arr = close.values
    mid_arr = mid_signal.values

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_pos = 0
                entry_mid = mid_arr[i]
        else:
            bars_in_pos += 1
            cond_exit_mid = (
                not np.isnan(entry_mid) and close_arr[i] >= entry_mid
            )
            cond_exit_time = bars_in_pos >= hold_max
            if cond_exit_mid or cond_exit_time:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0
                entry_mid = np.nan

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits