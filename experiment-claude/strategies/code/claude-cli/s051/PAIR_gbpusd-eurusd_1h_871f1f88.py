import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "umbral_entrada": (1.2, 3.5, "float"),
    "umbral_salida": (0.1, 1.2, "float"),
    "hold_max": (20, 300, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / std.replace(0, np.nan)
    return spread, media, std, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    spread, media, std, z = _spread_zscore(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["std_spread"] = std
    out["zscore"] = z
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    _, _, _, z = _spread_zscore(df_a, df_b, ventana)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if estado == 0:
                continue
            # sin dato válido, no se puede evaluar salida por z; solo cuenta el hold
            barras_en_posicion += 1
            if barras_en_posicion >= hold_max:
                if estado == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                estado = 0
                barras_en_posicion = 0
            continue

        if estado == 0:
            if zi <= -umbral_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_posicion = 0
            elif zi >= umbral_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_posicion = 0
        elif estado == 1:
            barras_en_posicion += 1
            if abs(zi) <= umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if abs(zi) <= umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto