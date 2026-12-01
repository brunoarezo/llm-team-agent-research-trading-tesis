import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "horas_max": (6, 48, "int"),
}


def indicators(df_a, df_b, ventana, ventana_z, umbral_z, horas_max):
    ret_a = df_a["close"].pct_change(ventana)
    ret_b = df_b["close"].pct_change(ventana)

    spread = ret_a - ret_b
    media = spread.rolling(ventana_z).mean()
    desvio = spread.rolling(ventana_z).std()

    zscore = (spread - media) / desvio.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, ventana_z, umbral_z, horas_max):
    ind = indicators(df_a, df_b, ventana, ventana_z, umbral_z, horas_max)
    z = ind["zscore"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_prev = z.shift(1)

    cruza_cero_desde_abajo = (z_prev < 0) & (z >= 0)
    cruza_cero_desde_arriba = (z_prev > 0) & (z <= 0)

    entradas_largo_cruda = (z < -umbral_z) & z.notna()
    entradas_corto_cruda = (z > umbral_z) & z.notna()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    entradas_largo_vals = entradas_largo_cruda.values
    entradas_corto_vals = entradas_corto_cruda.values
    cruza_arriba_vals = cruza_cero_desde_abajo.values
    cruza_abajo_vals = cruza_cero_desde_arriba.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if np.isnan(z_vals[i]):
            continue

        if posicion == 1:
            barras_en_posicion += 1
            if cruza_abajo_vals[i] or barras_en_posicion >= horas_max:
                sl[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if cruza_arriba_vals[i] or barras_en_posicion >= horas_max:
                sc[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if entradas_largo_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif entradas_corto_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto