import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (8, 40, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "k_vol": (1.2, 3.0, "float"),
    "n_min": (5, 40, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_atr, k_rango, k_vol, n_min, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango = (high - low)
    rango_media = rango.rolling(window=n_atr, min_periods=n_atr).mean()
    vol_media = volume.rolling(window=n_atr, min_periods=n_atr).mean()

    cierre_umbral = high - 0.33 * rango
    min_n = low.rolling(window=n_min, min_periods=n_min).min()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_media"] = rango_media
    out["rango_ratio"] = rango / rango_media
    out["vol_media"] = vol_media
    out["vol_ratio"] = volume / vol_media
    out["cierre_umbral"] = cierre_umbral
    out["cierre_posicion"] = close - cierre_umbral
    out["min_n"] = min_n
    out["es_min_n"] = (low <= min_n).astype(float)
    out["open"] = open_
    out["low"] = low
    out["close"] = close
    return out


def generate_signals(df, n_atr, k_rango, k_vol, n_min, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango = (high - low)
    rango_media = rango.rolling(window=n_atr, min_periods=n_atr).mean()
    vol_media = volume.rolling(window=n_atr, min_periods=n_atr).mean()
    cierre_umbral = high - 0.33 * rango
    min_n = low.rolling(window=n_min, min_periods=n_min).min()

    cond_rango = rango > (k_rango * rango_media)
    cond_cierre = close > cierre_umbral
    cond_vol = volume > (k_vol * vol_media)
    cond_min = low <= min_n

    senal = (cond_rango & cond_cierre & cond_vol & cond_min).fillna(False)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    senal_vals = senal.to_numpy()
    open_vals = open_.to_numpy()
    low_vals = low.to_numpy()
    close_vals = close.to_numpy()

    in_trade = False
    entry_open = 0.0
    entry_low = 0.0
    bars_held = 0

    for i in range(n):
        if not in_trade:
            if senal_vals[i]:
                entries_arr[i] = True
                in_trade = True
                entry_open = open_vals[i]
                entry_low = low_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            salir = False
            if close_vals[i] > entry_open:
                salir = True
            elif close_vals[i] < entry_low:
                salir = True
            elif bars_held >= hold_max:
                salir = True

            if salir:
                exits_arr[i] = True
                in_trade = False

    entries = pd.Series(entries_arr, index=df.index, dtype=bool)
    exits = pd.Series(exits_arr, index=df.index, dtype=bool)

    return entries, exits