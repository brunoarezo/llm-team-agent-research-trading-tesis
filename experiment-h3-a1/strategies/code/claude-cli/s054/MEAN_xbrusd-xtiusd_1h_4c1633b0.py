import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "max_barras": (5, 60, "int"),
    "umbral_impulso": (0.3, 2.5, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, umbral_impulso):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0, np.nan)

    impulso = (z - z.shift(4)).abs()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["impulso"] = impulso

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, umbral_impulso):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, umbral_impulso)
    z = ind["z"]
    impulso = ind["impulso"]

    umbral_stop = umbral_entrada + 2.0

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    impulso_vals = impulso.values

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        impi = impulso_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            valido = not np.isnan(impi)
            if valido and zi < -umbral_entrada and impi > umbral_impulso:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and zi > umbral_entrada and impi > umbral_impulso:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif zi < -umbral_stop:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif barras_en_pos >= max_barras:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif zi > umbral_stop:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif barras_en_pos >= max_barras:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto