import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "norm_n": (20, 150, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_factor": (0.5, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, norm_n, umbral_entrada, hold_max, vol_factor):
    ret_a = df_a["close"].pct_change(ventana)
    ret_b = df_b["close"].pct_change(ventana)
    d = ret_a - ret_b
    d_std = d.rolling(norm_n).std()
    z = d / d_std

    vol_med_a = df_a["volume"].rolling(norm_n).median()
    vol_med_b = df_b["volume"].rolling(norm_n).median()
    vol_ok = (df_a["volume"] >= vol_med_a * vol_factor) & (df_b["volume"] >= vol_med_b * vol_factor)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["d_std"] = d_std
    out["z"] = z
    out["vol_med_a"] = vol_med_a
    out["vol_med_b"] = vol_med_b
    out["vol_ok"] = vol_ok.astype(float)
    return out


def generate_signals(df_a, df_b, ventana, norm_n, umbral_entrada, hold_max, vol_factor):
    ind = indicators(df_a, df_b, ventana, norm_n, umbral_entrada, hold_max, vol_factor)
    d_vals = ind["d"].to_numpy()
    z_vals = ind["z"].to_numpy()
    vol_ok_vals = ind["vol_ok"].to_numpy()
    n = len(df_a.index)

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    pos = 0
    entry_bar = -1

    for t in range(n):
        d_t = d_vals[t]
        z_t = z_vals[t]
        vol_t = vol_ok_vals[t]

        d_valid = not np.isnan(d_t)
        z_valid = not np.isnan(z_t)
        vol_valid = (not np.isnan(vol_t)) and (vol_t > 0.5)

        exited = False

        if pos == 1:
            bars_held = t - entry_bar
            if (d_valid and d_t >= 0.0) or bars_held >= hold_max:
                salidas_largo[t] = True
                pos = 0
                exited = True
        elif pos == -1:
            bars_held = t - entry_bar
            if (d_valid and d_t <= 0.0) or bars_held >= hold_max:
                salidas_corto[t] = True
                pos = 0
                exited = True

        if pos == 0 and not exited and z_valid and vol_valid:
            if z_t < -umbral_entrada:
                entradas_largo[t] = True
                pos = 1
                entry_bar = t
            elif z_t > umbral_entrada:
                entradas_corto[t] = True
                pos = -1
                entry_bar = t

    idx = df_a.index
    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto