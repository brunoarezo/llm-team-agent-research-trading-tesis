import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.5, "float"),
    "disp_min": (0.2, 0.9, "float"),
    "hold_max": (10, 200, "int"),
}


def _log_spread(df_a, df_b):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]
    spread = np.log(close_a / close_b)
    return spread, common_idx


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, disp_min, hold_max):
    spread, common_idx = _log_spread(df_a, df_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    ventana_larga = max(ventana * 5, 500)
    desv_larga = spread.rolling(window=ventana_larga, min_periods=ventana_larga).std()

    z = (spread - media) / desv
    dispersion_viva = desv > (disp_min * desv_larga)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "desv_larga": desv_larga,
            "z": z,
            "dispersion_viva": dispersion_viva,
        },
        index=common_idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, disp_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, disp_min, hold_max)

    z = ind["z"]
    dispersion_viva = ind["dispersion_viva"].fillna(False)

    valid = z.notna() & dispersion_viva

    entradas_largo = valid & (z < -umbral_z_entrada)
    entradas_corto = valid & (z > umbral_z_entrada)

    # Salida por retorno a la media (independiente de la validez de dispersión)
    z_valid = z.notna()
    salida_largo_z = z_valid & (z > -umbral_z_salida)
    salida_corto_z = z_valid & (z < umbral_z_salida)

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)
    entradas_largo_final = pd.Series(False, index=z.index)
    entradas_corto_final = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    entrada_largo_vals = entradas_largo.values
    entrada_corto_vals = entradas_corto.values
    salida_largo_vals = salida_largo_z.values
    salida_corto_vals = salida_corto_z.values

    out_entradas_largo = np.zeros(n, dtype=bool)
    out_salidas_largo = np.zeros(n, dtype=bool)
    out_entradas_corto = np.zeros(n, dtype=bool)
    out_salidas_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if entrada_largo_vals[i]:
                posicion = 1
                barras_en_pos = 0
                out_entradas_largo[i] = True
            elif entrada_corto_vals[i]:
                posicion = -1
                barras_en_pos = 0
                out_entradas_corto[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if salida_largo_vals[i] or barras_en_pos >= hold_max:
                out_salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salida_corto_vals[i] or barras_en_pos >= hold_max:
                out_salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo_final = pd.Series(out_entradas_largo, index=z.index)
    salidas_largo_final = pd.Series(out_salidas_largo, index=z.index)
    entradas_corto_final = pd.Series(out_entradas_corto, index=z.index)
    salidas_corto_final = pd.Series(out_salidas_corto, index=z.index)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final