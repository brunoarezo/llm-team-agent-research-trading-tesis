import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (15, 300, "int"),
    "z_entrada": (0.5, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (2, 24, "int"),
}


def _weekend_mask(index):
    # Sábado=5, Domingo=6 (según calendario de la propia barra, ya cerrada)
    dow = index.dayofweek
    return (dow == 5) | (dow == 6)


def indicators(df_a, df_b, z_len, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=z_len, min_periods=z_len).mean()
    desv = log_ratio.rolling(window=z_len, min_periods=z_len).std(ddof=0)

    z = (log_ratio - media) / desv.replace(0, np.nan)

    es_finde = pd.Series(_weekend_mask(log_ratio.index), index=log_ratio.index)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["es_finde"] = es_finde
    return out


def generate_signals(df_a, df_b, z_len, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, z_len, z_entrada, z_salida, hold_max)
    z = ind["z"]
    es_finde = ind["es_finde"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    finde_vals = es_finde.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        fi = finde_vals[i]

        if np.isnan(zi):
            # sin dato válido, no se puede operar esta barra
            if estado != 0:
                barras_en_pos += 1
            continue

        if estado == 0:
            # Buscar entrada: spread barato solo en fin de semana
            if fi and zi < -z_entrada:
                entradas_largo.iat[i] = True
                estado = 1
                barras_en_pos = 0
            elif fi and zi > z_entrada:
                entradas_corto.iat[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if zi > -z_salida or barras_en_pos >= hold_max:
                salidas_largo.iat[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if zi < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iat[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto