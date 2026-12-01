import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (5, 60, "int"),
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, lookback, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a.diff(ventana)
    ret_b = log_b.diff(ventana)

    spread = ret_a - ret_b

    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desv = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    df = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "spread": spread,
            "media": media,
            "desv": desv,
            "zscore": z,
        }
    )
    return df


def generate_signals(df_a, df_b, ventana, lookback, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, lookback, entry_z, exit_z, hold_max)
    z = ind["zscore"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto