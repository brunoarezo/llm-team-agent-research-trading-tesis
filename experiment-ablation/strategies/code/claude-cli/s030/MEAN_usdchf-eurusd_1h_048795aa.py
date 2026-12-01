import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (40, 250, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "barras_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max):
    # df_a = usdchf, df_b = eurusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # spread = log(usdchf) + log(eurusd) ~ log(1 / eurchf_implicito)
    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max)
    z = ind["zscore"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if estado != 0 else 0
            continue

        if estado == 0:
            # Buscar entrada: spread barato -> largo; spread caro -> corto
            if zi <= -umbral_entrada:
                entradas_largo.iat[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi >= umbral_entrada:
                entradas_corto.iat[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if zi >= -umbral_salida or barras_en_pos >= barras_max:
                salidas_largo.iat[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if zi <= umbral_salida or barras_en_pos >= barras_max:
                salidas_corto.iat[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto