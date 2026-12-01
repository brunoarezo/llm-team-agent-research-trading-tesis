import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (50, 250, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 0.8, "float"),
    "hold_max": (20, 130, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desviacion

    out = pd.DataFrame(
        {
            "log_eurusd": log_a,
            "log_gbpusd": log_b,
            "spread": spread,
            "media_spread": media,
            "desviacion_spread": desviacion,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    idx = ind.index
    z = ind["zscore"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_pos = None

    z_values = z.to_numpy()
    n = len(idx)

    for i in range(n):
        zi = z_values[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                state = 1
                entry_pos = i
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                state = -1
                entry_pos = i

        elif state == 1:
            barras_en_pos = i - entry_pos
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                entry_pos = None

        elif state == -1:
            barras_en_pos = i - entry_pos
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                entry_pos = None

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto