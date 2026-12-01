import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "mult_vol": (0.8, 2.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, mult_vol, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(ventana, min_periods=ventana).mean()
    std = ratio.rolling(ventana, min_periods=ventana).std()
    z = (ratio - media) / std

    ventana_larga = 4 * ventana
    std_larga = ratio.rolling(ventana_larga, min_periods=ventana_larga).std()

    filtro_dispersion = std < (mult_vol * std_larga)

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["std_larga"] = std_larga
    out["filtro_dispersion"] = filtro_dispersion
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, mult_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, mult_vol, hold_max)
    z = ind["z"]
    filtro = ind["filtro_dispersion"]

    valido = z.notna() & filtro.notna()

    entradas_largo = (z < -umbral_z) & filtro & valido
    entradas_corto = (z > umbral_z) & filtro & valido

    salida_por_reversion = z.abs() < umbral_salida

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = z.index
    el_arr = entradas_largo.values
    ec_arr = entradas_corto.values
    sr_arr = salida_por_reversion.fillna(False).values
    sl_arr = np.zeros(n, dtype=bool)
    sc_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if sr_arr[i] or barras_en_pos >= hold_max:
                sl_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if sr_arr[i] or barras_en_pos >= hold_max:
                sc_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if el_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif ec_arr[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(sl_arr, index=idx)
    salidas_corto = pd.Series(sc_arr, index=idx)

    # Asegurar exclusividad: entradas no coinciden en la misma barra
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto