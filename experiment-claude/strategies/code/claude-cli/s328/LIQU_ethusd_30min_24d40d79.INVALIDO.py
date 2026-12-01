import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k_caida": (1.0, 3.5, "float"),
    "k_vol": (1.1, 3.0, "float"),
    "k_objetivo": (0.2, 2.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, vol_n, k_caida, k_vol, k_objetivo, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    # desviación típica de retornos de las últimas vol_n barras, sin incluir la barra actual
    ret_std = ret.rolling(vol_n, min_periods=vol_n).std().shift(1)

    # media del volumen de tics de las últimas vol_n barras, sin incluir la barra actual
    vol_mean = volume.rolling(vol_n, min_periods=vol_n).mean().shift(1)

    rng = (high - low)
    # posición del cierre dentro del rango de su propia barra: 0 = cierre en el low, 1 = cierre en el high
    close_pos = (close - low) / rng.replace(0, np.nan)

    caida_umbral = -k_caida * ret_std
    vol_ratio = volume / vol_mean

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["caida_umbral"] = caida_umbral
    out["vol_mean"] = vol_mean
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["k_vol"] = k_vol
    out["k_objetivo"] = k_objetivo
    return out


def generate_signals(df, vol_n, k_caida, k_vol, k_objetivo, hold_max):
    ind = indicators(df, vol_n, k_caida, k_vol, k_objetivo, hold_max)

    desplome = ind["ret"] < ind["caida_umbral"]
    actividad_forzada = ind["vol_ratio"] > k_vol
    cierre_debil = ind["close_pos"] < (1.0 / 3.0)

    señal = (desplome & actividad_forzada & cierre_debil).fillna(False)

    # entrada en la apertura de la barra siguiente
    entries = señal.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()
    ret_std_arr = ind["ret_std"].to_numpy()
    entries_arr = entries.to_numpy()

    in_pos = False
    entry_idx = -1
    entry_open = np.nan
    entry_std = np.nan

    for i in range(n):
        if in_pos:
            bars_held = i - entry_idx
            objetivo = entry_open + k_objetivo * entry_std
            if (not np.isnan(objetivo) and close[i] > objetivo) or bars_held >= hold_max:
                exits.iloc[i] = True
                in_pos = False

        if (not in_pos) and entries_arr[i]:
            # la señal usa el std calculado en la barra previa (señal), no la de entrada
            std_val = ret_std_arr[i - 1] if i - 1 >= 0 else np.nan
            if np.isnan(std_val):
                continue
            in_pos = True
            entry_idx = i
            entry_open = open_[i]
            entry_std = std_val

    return entries, exits