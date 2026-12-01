import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 240, "int"),
    "z_in": (1.0, 2.0, "float"),
    "z_exit": (0.0, 0.5, "float"),
    "hold_bars": (12, 48, "int"),
}


def indicators(df_a, df_b, lookback, z_in, z_exit, hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desviacion = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - media) / desviacion

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_in, z_exit, hold_bars):
    ind = indicators(df_a, df_b, lookback, z_in, z_exit, hold_bars)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            continue

        if posicion == 0:
            if zv < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zv > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1

            if posicion == 1:
                if abs(zv) <= z_exit or barras_en_posicion >= hold_bars:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if abs(zv) <= z_exit or barras_en_posicion >= hold_bars:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto