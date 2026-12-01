import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_corta": (10, 80, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "min_dispersion": (0.5, 1.5, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df_a, df_b, ventana_corta, umbral_z, umbral_salida, min_dispersion, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(ventana_corta, min_periods=ventana_corta).mean().shift(1)
    sigma = log_ratio.rolling(ventana_corta, min_periods=ventana_corta).std().shift(1)

    z = (log_ratio - media) / sigma

    ventana_larga = ventana_corta * 5
    mediana_sigma = sigma.rolling(ventana_larga, min_periods=ventana_larga).median().shift(1)
    dispersion_ok = sigma > (min_dispersion * mediana_sigma)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["mediana_sigma"] = mediana_sigma
    out["dispersion_ok"] = dispersion_ok

    return out


def generate_signals(df_a, df_b, ventana_corta, umbral_z, umbral_salida, min_dispersion, hold_max):
    ind = indicators(df_a, df_b, ventana_corta, umbral_z, umbral_salida, min_dispersion, hold_max)

    z = ind["z"]
    dispersion_ok = ind["dispersion_ok"].fillna(False)

    valid = z.notna() & dispersion_ok

    entradas_largo = valid & (z < -umbral_z)
    entradas_corto = valid & (z > umbral_z)

    z_abs = z.abs()
    salidas_por_convergencia = z.notna() & (z_abs < umbral_salida)

    n = len(df_a)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_conv_arr = salidas_por_convergencia.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    en_largo = False
    en_corto = False
    barras_en_posicion = 0

    for i in range(n):
        if en_largo:
            barras_en_posicion += 1
            salir = salidas_conv_arr[i] or (barras_en_posicion >= hold_max)
            if salir:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_posicion = 0
        elif en_corto:
            barras_en_posicion += 1
            salir = salidas_conv_arr[i] or (barras_en_posicion >= hold_max)
            if salir:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_posicion = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_posicion = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_posicion = 0

    entradas_largo_final = pd.Series(entradas_largo_arr, index=df_a.index) & ~pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto_final = pd.Series(entradas_corto_arr, index=df_a.index) & ~pd.Series(salidas_corto_arr, index=df_a.index)

    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=df_a.index)

    only_entry_long = entradas_largo_final & ~entradas_corto_final
    only_entry_short = entradas_corto_final & ~only_entry_long

    return only_entry_long, salidas_largo, only_entry_short, salidas_corto