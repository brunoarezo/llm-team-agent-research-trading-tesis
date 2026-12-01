import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    mediana_desv = desv.rolling(500, min_periods=100).median()
    filtro_amplitud = desv > mediana_desv

    z_prev = z.shift(1)
    filtro_amplitud_prev = filtro_amplitud.shift(1)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["filtro_amplitud"] = filtro_amplitud
    out["z_prev"] = z_prev
    out["filtro_amplitud_prev"] = filtro_amplitud_prev
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    idx = ind.index

    z_prev = ind["z_prev"]
    filtro_prev = ind["filtro_amplitud_prev"].fillna(False)

    entradas_largo = (z_prev < -umbral_z) & filtro_prev
    entradas_corto = (z_prev > umbral_z) & filtro_prev

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_final = pd.Series(False, index=idx)
    entradas_corto_final = pd.Series(False, index=idx)

    z_vals = z_prev.values
    n = len(idx)

    for i in range(n):
        zi = z_vals[i]
        zi_valida = not pd.isna(zi)

        if en_largo:
            barras_en_pos += 1
            salir = False
            if zi_valida and abs(zi) < umbral_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = False
            if zi_valida and abs(zi) < umbral_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo.iloc[i]:
                entradas_largo_final.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto.iloc[i]:
                entradas_corto_final.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto