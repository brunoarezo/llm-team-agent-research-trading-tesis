import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (100, 1000, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max):
    idx_comun = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx_comun, "close"]
    close_b = df_b.loc[idx_comun, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media_spread = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desviacion_spread = spread.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)

    zscore = (spread - media_spread) / desviacion_spread
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=idx_comun)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media_spread"] = media_spread
    out["desviacion_spread"] = desviacion_spread
    out["zscore"] = zscore
    out["umbral_entrada"] = z_entrada
    out["umbral_salida"] = z_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0
    barras_en_posicion = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if zv <= -z_entrada:
                posicion = 1
                barras_en_posicion = 0
                entradas_largo.iloc[i] = True
            elif zv >= z_entrada:
                posicion = -1
                barras_en_posicion = 0
                entradas_corto.iloc[i] = True

        elif posicion == 1:
            barras_en_posicion += 1
            if zv >= -z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if zv <= z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto