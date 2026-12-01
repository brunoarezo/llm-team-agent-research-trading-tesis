import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_ruptura": (2.5, 5.0, "float"),
    "max_barras": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_ruptura, max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_acum_a = np.log(close_a / close_a.shift(ventana))
    ret_acum_b = np.log(close_b / close_b.shift(ventana))

    spread = ret_acum_a - ret_acum_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_acum_a"] = ret_acum_a
    out["ret_acum_b"] = ret_acum_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_ruptura, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_ruptura, max_barras)
    z = ind["zscore"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            cruzo_cero = zi >= 0.0
            ruptura = zi < -umbral_ruptura
            tiempo_agotado = barras_en_pos >= max_barras
            if cruzo_cero or ruptura or tiempo_agotado:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            cruzo_cero = zi <= 0.0
            ruptura = zi > umbral_ruptura
            tiempo_agotado = barras_en_pos >= max_barras
            if cruzo_cero or ruptura or tiempo_agotado:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto