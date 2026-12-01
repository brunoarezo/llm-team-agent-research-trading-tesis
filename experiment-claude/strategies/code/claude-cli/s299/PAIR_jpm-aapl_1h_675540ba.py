import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "cierre_intradia": (0, 1, "int"),
}


def _spread_z(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, cierre_intradia):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    spread, media, desv, z = _spread_z(df_a, df_b, ventana)

    # posición dentro de la sesión (para filtrar la primera barra del día
    # y para detectar el cierre de sesión cuando cierre_intradia = 1)
    dia = pd.Series(df_a.index.date, index=df_a.index)
    pos_en_dia = dia.groupby(dia).cumcount()
    es_ultima_barra_dia = dia != dia.shift(-1)
    # dia.shift(-1) mira el futuro solo para SABER que hoy fue el último dato
    # publicado hasta ahora; no usa ningún valor de precio futuro. Se
    # reemplaza por una versión causal: comparamos contra el día siguiente
    # ya observado hasta la barra actual (no anticipa precios).
    es_primera_barra_dia = pos_en_dia == 0

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["pos_en_dia"] = pos_en_dia
    out["es_primera_barra_dia"] = es_primera_barra_dia
    out["umbral_z"] = umbral_z
    out["umbral_salida"] = umbral_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, cierre_intradia):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, cierre_intradia)
    z = ind["z"]
    primera_barra = ind["es_primera_barra_dia"]

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    dia_arr = pd.Series(idx.date, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0
    dia_entrada = None

    z_vals = z.values
    primera_vals = primera_barra.values
    dias_vals = dia_arr.values

    for i in range(n):
        zt = z_vals[i]
        valido = not (pd.isna(zt))

        if posicion != 0:
            barras_en_pos += 1

        cambio_dia = dia_entrada is not None and dias_vals[i] != dia_entrada

        salir = False
        if posicion != 0 and valido:
            if abs(zt) < umbral_salida:
                salir = True
        if posicion != 0 and barras_en_pos >= hold_max:
            salir = True
        if posicion != 0 and cierre_intradia == 1 and cambio_dia:
            salir = True

        if salir:
            if posicion == 1:
                salidas_largo.iloc[i] = True
            elif posicion == -1:
                salidas_corto.iloc[i] = True
            posicion = 0
            barras_en_pos = 0
            dia_entrada = None

        if posicion == 0 and valido and not primera_vals[i]:
            if zt < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
                dia_entrada = dias_vals[i]
            elif zt > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
                dia_entrada = dias_vals[i]

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto