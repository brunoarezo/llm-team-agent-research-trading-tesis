import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "barras_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ma_a = close_a.rolling(window=ventana, min_periods=ventana).mean()
    ma_b = close_b.rolling(window=ventana, min_periods=ventana).mean()

    desv_rel_a = close_a / ma_a - 1.0
    desv_rel_b = close_b / ma_b - 1.0

    spread = desv_rel_a - desv_rel_b

    media_spread = spread.rolling(window=ventana, min_periods=ventana).mean()
    std_spread = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media_spread) / std_spread

    out = pd.DataFrame(index=df_a.index)
    out["desv_rel_a"] = desv_rel_a
    out["desv_rel_b"] = desv_rel_b
    out["spread"] = spread
    out["media_spread"] = media_spread
    out["std_spread"] = std_spread
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max)
    z = ind["zscore"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) <= umbral_salida or barras_en_posicion >= barras_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) <= umbral_salida or barras_en_posicion >= barras_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto