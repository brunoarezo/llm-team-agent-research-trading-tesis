import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "n_hold": (12, 240, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, n_hold):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, n_hold):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, n_hold)
    z = ind["z"]
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # z usa barras ya cerradas (rolling estándar, sin center), no hay lookahead.
    z_valid = z.notna()

    entradas_largo_raw = z_valid & (z < -umbral_entrada)
    entradas_corto_raw = z_valid & (z > umbral_entrada)
    salidas_por_reversion = z_valid & (z.abs() < umbral_salida)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i, t in enumerate(idx):
        if position == 0:
            if entradas_largo_raw.iloc[i]:
                entradas_largo.iloc[i] = True
                position = 1
                barras_en_posicion = 0
            elif entradas_corto_raw.iloc[i]:
                entradas_corto.iloc[i] = True
                position = -1
                barras_en_posicion = 0
        elif position == 1:
            barras_en_posicion += 1
            if salidas_por_reversion.iloc[i] or barras_en_posicion >= n_hold:
                salidas_largo.iloc[i] = True
                position = 0
                barras_en_posicion = 0
        elif position == -1:
            barras_en_posicion += 1
            if salidas_por_reversion.iloc[i] or barras_en_posicion >= n_hold:
                salidas_corto.iloc[i] = True
                position = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto