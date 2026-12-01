import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    spread, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    desv_mediana = desv.rolling(window=250, min_periods=ventana).median()
    filtro_desv_amplia = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index.copy())
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    out["desv_mediana_250"] = desv_mediana
    out["filtro_desv_amplia"] = filtro_desv_amplia
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    spread, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    desv_mediana = desv.rolling(window=250, min_periods=ventana).median()
    filtro_desv_amplia = (desv > desv_mediana).fillna(False)

    z_valido = z.notna()

    entradas_largo = (z < -umbral_z_entrada) & filtro_desv_amplia & z_valido
    entradas_corto = (z > umbral_z_entrada) & filtro_desv_amplia & z_valido

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    # Mutuamente excluyentes por construcción (umbral_z_entrada > 0,
    # z no puede ser simultáneamente < -umbral y > umbral).

    abs_z = z.abs()
    salidas_largo = ((abs_z <= umbral_z_salida) & z_valido).fillna(False)
    salidas_corto = salidas_largo.copy()

    # Simulamos el conteo de barras en posición para aplicar hold_max,
    # sin usar información futura: se recorre hacia adelante sobre el
    # estado determinado únicamente por entradas/salidas pasadas.
    n = len(z)
    en_largo = False
    en_corto = False
    barras_en_pos = 0

    salidas_largo_arr = salidas_largo.to_numpy(copy=True)
    salidas_corto_arr = salidas_corto.to_numpy(copy=True)
    entradas_largo_arr = entradas_largo.to_numpy(copy=True)
    entradas_corto_arr = entradas_corto.to_numpy(copy=True)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
            if salidas_largo_arr[i]:
                en_largo = False
                barras_en_pos = 0
            entradas_largo_arr[i] = False
            entradas_corto_arr[i] = False
        elif en_corto:
            barras_en_pos += 1
            if barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
            if salidas_corto_arr[i]:
                en_corto = False
                barras_en_pos = 0
            entradas_largo_arr[i] = False
            entradas_corto_arr[i] = False
        else:
            salidas_largo_arr[i] = False
            salidas_corto_arr[i] = False
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=z.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto