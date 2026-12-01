import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 60, "int"),
    "k": (0.5, 3.0, "float"),
    "vol_mult": (1.1, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, vol_lookback, k, vol_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))
    r2 = np.log(close / close.shift(2))

    r2_std = r2.rolling(vol_lookback).std()
    threshold = -k * r2_std

    vol_avg = volume.rolling(vol_lookback).mean()
    vol_ratio = volume / vol_avg

    imbalance = (log_ret < 0) & (log_ret.shift(1) < 0) & (r2 < threshold)
    tick_confirm = vol_ratio > vol_mult

    setup = (imbalance & tick_confirm).astype(float)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["r2"] = r2
    out["r2_std"] = r2_std
    out["threshold"] = threshold
    out["vol_ratio"] = vol_ratio
    out["setup"] = setup

    return out


def generate_signals(df, vol_lookback, k, vol_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))
    r2 = np.log(close / close.shift(2))

    r2_std = r2.rolling(vol_lookback).std()
    threshold = -k * r2_std

    vol_avg = volume.rolling(vol_lookback).mean()
    vol_ratio = volume / vol_avg

    imbalance = (log_ret < 0) & (log_ret.shift(1) < 0) & (r2 < threshold)
    tick_confirm = vol_ratio > vol_mult

    setup = imbalance & tick_confirm

    # entrada en la apertura de la barra siguiente al setup (señal desplazada 1)
    entries = setup.shift(1).fillna(False).astype(bool)

    # nivel de referencia: close previo al inicio del desequilibrio de dos barras
    # (close.shift(2) en la barra donde se detecta el setup, es decir close.shift(3)
    #  respecto a la barra de entrada, ya que la entrada ocurre una barra despues del setup)
    reference_level = close.shift(2)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ref_arr = reference_level.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    ref_value = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            reverted = (not np.isnan(ref_value)) and (close_arr[i] > ref_value)
            timed_out = bars_held >= hold_max
            if reverted or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                ref_value = np.nan
                continue

        if entries_arr[i] and not in_position:
            in_position = True
            bars_held = 0
            # el nivel de referencia corresponde a la barra del setup (i-1),
            # que es close.shift(2) evaluado en esa barra -> close.shift(3) en i
            ref_value = ref_arr[i - 1] if i - 1 >= 0 else np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits