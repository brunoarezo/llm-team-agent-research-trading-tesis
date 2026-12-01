import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "max_barras": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, max_barras):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    mediana_desv = desv.rolling(window=500, min_periods=ventana).median()
    filtro_vol = desv <= (2.0 * mediana_desv)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["filtro_vol"] = filtro_vol

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, umbral_stop, max_barras)

    z = ind["z"]
    filtro_vol = ind["filtro_vol"].fillna(False)

    z_valido = z.notna()

    entradas_largo = z_valido & filtro_vol & (z < -umbral_z)
    entradas_corto = z_valido & filtro_vol & (z > umbral_z)

    # Aseguramos exclusividad estricta entre entradas (no pueden coincidir,
    # pero se refuerza explícitamente por seguridad numérica).
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        zi_valida = not math.isnan(zi) if zi is not None else False

        if en_largo:
            barras_en_pos += 1
            salir = False
            if zi_valida:
                if zi > -umbral_salida:
                    salir = True
                elif zi < -umbral_stop:
                    salir = True
            if barras_en_pos >= max_barras:
                salir = True
            if salir:
                salidas_largo_vals[i] = True
                en_largo = False
                barras_en_pos = 0

        elif en_corto:
            barras_en_pos += 1
            salir = False
            if zi_valida:
                if zi < umbral_salida:
                    salir = True
                elif zi > umbral_stop:
                    salir = True
            if barras_en_pos >= max_barras:
                salir = True
            if salir:
                salidas_corto_vals[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_vals, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_vals, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto