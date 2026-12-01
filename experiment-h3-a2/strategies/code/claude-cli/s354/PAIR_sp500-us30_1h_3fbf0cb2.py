import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 100, "int"),
    "z_entry": (1.5, 3.5, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _compute_z(df_a, df_b, lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx)
    close_b = close_b.reindex(idx)

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(window=lookback, min_periods=lookback).mean()
    desv = r.rolling(window=lookback, min_periods=lookback).std()
    z = (r - media) / desv

    desv_mediana = desv.rolling(window=lookback * 5, min_periods=lookback * 5).median()

    return r, media, desv, z, desv_mediana


def indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max):
    r, media, desv, z, desv_mediana = _compute_z(df_a, df_b, lookback)

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max):
    r, media, desv, z, desv_mediana = _compute_z(df_a, df_b, lookback)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    desv_vals = desv.to_numpy()
    desv_med_vals = desv_mediana.to_numpy()

    filtro_vol = desv_vals > desv_med_vals

    z_prev = np.roll(z_vals, 1)
    z_prev[0] = np.nan

    cruza_abajo = (z_prev >= -z_entry) & (z_vals < -z_entry)
    cruza_arriba = (z_prev <= z_entry) & (z_vals > z_entry)

    valido = (
        ~np.isnan(z_vals)
        & ~np.isnan(z_prev)
        & ~np.isnan(desv_vals)
        & ~np.isnan(desv_med_vals)
        & filtro_vol
    )

    entrada_largo_arr = cruza_abajo & valido
    entrada_corto_arr = cruza_arriba & valido

    salida_largo_arr = np.zeros(n, dtype=bool)
    salida_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        tiene_z = not np.isnan(zi)

        if posicion == 1:
            barras_en_pos += 1
            salir = False
            if tiene_z and zi > -z_exit:
                salir = True
            elif tiene_z and zi < -z_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salida_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if tiene_z and zi < z_exit:
                salir = True
            elif tiene_z and zi > z_stop:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salida_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entrada_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entrada_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0

    entrada_largo_arr = entrada_largo_arr & ~salida_largo_arr & ~salida_corto_arr
    entrada_corto_arr = entrada_corto_arr & ~salida_largo_arr & ~salida_corto_arr & ~entrada_largo_arr

    entradas_largo = pd.Series(entrada_largo_arr, index=idx)
    entradas_corto = pd.Series(entrada_corto_arr, index=idx)
    salidas_largo = pd.Series(salida_largo_arr, index=idx)
    salidas_corto = pd.Series(salida_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto