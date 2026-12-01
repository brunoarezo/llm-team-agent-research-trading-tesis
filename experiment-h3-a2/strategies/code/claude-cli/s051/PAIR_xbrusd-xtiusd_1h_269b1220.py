import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "max_barras": (5, 80, "int"),
    "stab_k": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, max_barras, stab_k):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    mediana_larga = spread.rolling(window=ventana, min_periods=ventana).median().abs()
    desv_norm = desv / mediana_larga.replace(0.0, np.nan)

    mediana_desv_norm = desv_norm.rolling(window=ventana, min_periods=ventana).median()
    estable = desv_norm <= (stab_k * mediana_desv_norm)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_norm"] = desv_norm
    out["mediana_desv_norm"] = mediana_desv_norm
    out["estable"] = estable

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, max_barras, stab_k):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, max_barras, stab_k)

    z = ind["z"]
    estable = ind["estable"].fillna(False)

    z_valido = z.notna()

    barato = z_valido & estable & (z < -umbral_z)
    caro = z_valido & estable & (z > umbral_z)

    cerca_de_cero = z_valido & (z.abs() < umbral_salida_z)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    barato_arr = barato.to_numpy()
    caro_arr = caro.to_numpy()
    cerca_arr = cerca_de_cero.to_numpy()

    idx = z.index

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if cerca_arr[i] or barras_en_pos >= max_barras:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cerca_arr[i] or barras_en_pos >= max_barras:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if barato_arr[i]:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif caro_arr[i]:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto