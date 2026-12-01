import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (40, 180, "int"),       # ventana de la media/desv. movil del spread (en barras de 4h)
    "z_in": (1.5, 3.0, "float"),    # umbral de entrada en desviaciones tipicas
    "z_out": (0.1, 1.0, "float"),   # umbral de salida (cruce hacia la media)
    "hold_max": (10, 90, "int"),    # maximo de barras en posicion antes de forzar salida
}


def _zscore(df_a, df_b, ma_n):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    media = s.rolling(window=ma_n, min_periods=ma_n).mean()
    desv = s.rolling(window=ma_n, min_periods=ma_n).std(ddof=0)
    z = (s - media) / desv.replace(0.0, np.nan)
    return s, media, desv, z


def indicators(df_a, df_b, ma_n, z_in, z_out, hold_max):
    s, media, desv, z = _zscore(df_a, df_b, ma_n)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ma_n, z_in, z_out, hold_max):
    _, _, _, z = _zscore(df_a, df_b, ma_n)
    idx = df_a.index
    n = len(idx)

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
            continue

        if posicion == 0:
            if zi <= -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto