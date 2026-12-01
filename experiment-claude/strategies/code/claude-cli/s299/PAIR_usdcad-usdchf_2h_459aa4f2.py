import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "vol_lookback_mult": (2, 8, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _spread_z(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(df_a.index)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    return spread, media, desv, z


def indicators(df_a, df_b, ventana, vol_lookback_mult, z_entry, z_exit, hold_max):
    spread, media, desv, z = _spread_z(df_a, df_b, ventana)

    vol_lookback = ventana * vol_lookback_mult
    desv_mediana = desv.rolling(window=vol_lookback, min_periods=vol_lookback).median()
    vol_amplia = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["vol_amplia"] = vol_amplia
    return out


def generate_signals(df_a, df_b, ventana, vol_lookback_mult, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ventana, vol_lookback_mult, z_entry, z_exit, hold_max)
    z = ind["z"]
    vol_amplia = ind["vol_amplia"].fillna(False)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_amplia.to_numpy()

    z_stop = z_entry + 2.0

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if vi and zi < -z_entry:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_arr[i] = True
            elif vi and zi > z_entry:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_arr[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            salir = (abs(zi) < z_exit) or (barras_en_pos >= hold_max) or (zi < -z_stop)
            if salir:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = (abs(zi) < z_exit) or (barras_en_pos >= hold_max) or (zi > z_stop)
            if salir:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto