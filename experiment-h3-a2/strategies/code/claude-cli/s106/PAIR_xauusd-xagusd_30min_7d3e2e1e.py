import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (100, 3000, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "hold_max": (10, 400, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    desv_valida = desv.where(desv > 0)

    zscore = (log_ratio - media) / desv_valida

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desv": desv_valida,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    idx = ind.index
    z = ind["zscore"].to_numpy()
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -entry_z:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > entry_z:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= exit_z or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= exit_z or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(salidas_largo, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(entradas_corto, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(salidas_corto, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto