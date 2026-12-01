import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "barras_maximas": (10, 100, "int"),
}


def _zscore_spread(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    media_a = log_a.rolling(window=ventana, min_periods=ventana).mean()
    std_a = log_a.rolling(window=ventana, min_periods=ventana).std()
    media_b = log_b.rolling(window=ventana, min_periods=ventana).mean()
    std_b = log_b.rolling(window=ventana, min_periods=ventana).std()

    z_a = (log_a - media_a) / std_a
    z_b = (log_b - media_b) / std_b

    spread = z_a - z_b

    media_spread = spread.rolling(window=ventana, min_periods=ventana).mean()
    std_spread = spread.rolling(window=ventana, min_periods=ventana).std()

    z_spread = (spread - media_spread) / std_spread

    return log_a, log_b, spread, media_spread, std_spread, z_spread


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, barras_maximas):
    log_a, log_b, spread, media_spread, std_spread, z_spread = _zscore_spread(
        df_a, df_b, ventana
    )

    resultado = pd.DataFrame(index=df_a.index)
    resultado["log_close_a"] = log_a
    resultado["log_close_b"] = log_b
    resultado["spread"] = spread
    resultado["media_spread"] = media_spread
    resultado["std_spread"] = std_spread
    resultado["z_spread"] = z_spread

    return resultado


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, barras_maximas):
    _, _, _, _, _, z_spread = _zscore_spread(df_a, df_b, ventana)

    n = len(z_spread)
    entradas_largo = pd.Series(False, index=z_spread.index)
    salidas_largo = pd.Series(False, index=z_spread.index)
    entradas_corto = pd.Series(False, index=z_spread.index)
    salidas_corto = pd.Series(False, index=z_spread.index)

    z_valores = z_spread.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        z = z_valores[i]

        if np.isnan(z):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if z <= -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z >= umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(z) <= umbral_z_salida or barras_en_posicion >= barras_maximas:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(z) <= umbral_z_salida or barras_en_posicion >= barras_maximas:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto