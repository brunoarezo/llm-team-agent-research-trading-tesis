import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def _log_ratio(df_a, df_b):
    return np.log(df_a["close"] / df_b["close"])


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    log_ratio = _log_ratio(df_a, df_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0).shift(1)
    log_ratio_prev = log_ratio.shift(1)

    z = (log_ratio_prev - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["log_ratio_prev"] = log_ratio_prev
    out["media_movil"] = media
    out["desv_std"] = desv
    out["z_score"] = z
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z_score"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zv < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zv > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if abs(zv) < umbral_salida or barras_en_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if abs(zv) < umbral_salida or barras_en_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto