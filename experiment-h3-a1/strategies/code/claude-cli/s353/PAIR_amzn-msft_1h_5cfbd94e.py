import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 80, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "z_salida": (0.1, 0.8, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 70, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv.replace(0.0, np.nan)
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    spread, media, desv, z = _spread_zscore(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    _, _, _, z = _spread_zscore(df_a, df_b, ventana)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    estado = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            if estado == 1:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
            elif estado == -1:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0
            continue

        if estado == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) < z_salida or abs(zi) > z_stop or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) < z_salida or abs(zi) > z_stop or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto