import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (200, 800, "int"),
    "umbral_entrada": (1.5, 3.0, "float"),
    "umbral_salida": (0.2, 1.0, "float"),
    "hold_max": (20, 120, "int"),
}


def _log_spread(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    s = np.log(close_a) - np.log(close_b)
    return s, idx


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    s, idx = _log_spread(df_a, df_b)

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (s - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    idx = ind.index
    z = ind["z"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    n = len(idx)

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            # Sin dato válido: no se opera ni se cierra por esta barra.
            continue

        if posicion == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto