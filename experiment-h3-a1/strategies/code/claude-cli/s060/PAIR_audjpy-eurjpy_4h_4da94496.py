import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (30, 250, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.05, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=z_n, min_periods=z_n).mean()
    desv = log_ratio.rolling(window=z_n, min_periods=z_n).std()

    zscore = (log_ratio - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, hold_max)
    zscore = ind["zscore"]

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    z_vals = zscore.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if z <= -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z >= z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if posicion == 1:
                if abs(z) <= z_salida or barras_en_posicion >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if abs(z) <= z_salida or barras_en_posicion >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto