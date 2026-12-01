import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_zscore(df_a, df_b, ma_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(df_a.index)
    media = spread.rolling(window=ma_n, min_periods=ma_n).mean()
    desviacion = spread.rolling(window=ma_n, min_periods=ma_n).std()
    z = (spread - media) / desviacion
    return spread, media, desviacion, z


def indicators(df_a, df_b, ma_n, z_in, z_out, hold_max):
    spread, media, desviacion, z = _spread_zscore(df_a, df_b, ma_n)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = z
    out["z_in"] = z_in
    out["z_out"] = z_out
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ma_n, z_in, z_out, hold_max):
    _, _, _, z = _spread_zscore(df_a, df_b, ma_n)

    n = len(z)
    z_vals = z.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if estado == 0:
            if zi < -z_in:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > z_in:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0

        elif estado == 1:
            barras_en_pos += 1
            if zi >= -z_out or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                estado = 0
                barras_en_pos = 0

        elif estado == -1:
            barras_en_pos += 1
            if zi <= z_out or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto