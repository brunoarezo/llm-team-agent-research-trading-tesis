import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
    "hold_max": (24, 300, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = -np.log(df_b["close"])

    a_norm = df_a["close"] / df_a["close"].rolling(ventana).mean()
    b_norm = df_b["close"] / df_b["close"].rolling(ventana).mean()

    std_a = log_a.rolling(ventana).std()
    std_b = log_b.rolling(ventana).std()

    a_std = log_a / std_a.replace(0, np.nan)
    b_std = log_b / std_b.replace(0, np.nan)

    spread = a_std - b_std

    media = spread.rolling(ventana).mean()
    desviacion = spread.rolling(ventana).std()
    zscore = (spread - media) / desviacion.replace(0, np.nan)

    return log_a, log_b, spread, media, desviacion, zscore


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    log_a, log_b, spread, media, desviacion, zscore = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["log_eurusd"] = log_a
    out["log_chfusd"] = log_b
    out["spread"] = spread
    out["spread_media"] = media
    out["spread_desviacion"] = desviacion
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    _, _, _, _, _, zscore = _spread_zscore(df_a, df_b, ventana)

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    z = zscore.to_numpy()

    posicion = 0  # 0 plano, 1 largo, -1 corto
    barras_en_posicion = 0

    for i in range(n):
        zi = z[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi <= -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi >= umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -umbral_salida or zi <= -umbral_stop or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= umbral_salida or zi >= umbral_stop or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto