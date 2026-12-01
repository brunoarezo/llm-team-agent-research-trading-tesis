import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desv
    return spread, media, desv, zscore


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    spread, media, desv, zscore = _spread_zscore(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    _, _, _, zscore = _spread_zscore(df_a, df_b, ventana)

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = zscore.to_numpy()

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            continue

        if posicion == 0:
            if z < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif z > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if z > -z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if z < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto