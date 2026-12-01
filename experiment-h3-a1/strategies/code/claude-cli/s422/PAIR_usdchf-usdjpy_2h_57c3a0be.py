import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (40, 260, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (8, 80, "int"),
    "z_stop": (3.0, 6.0, "float"),
}


def _zscore(df_a, df_b, lookback):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desvest = spread.rolling(window=lookback, min_periods=lookback).std(ddof=0)

    z = (spread - media) / desvest
    z = z.replace([np.inf, -np.inf], np.nan)

    return spread, media, desvest, z


def indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max, z_stop):
    spread, media, desvest, z = _zscore(df_a, df_b, lookback)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desvest"] = desvest
    out["zscore"] = z

    return out


def generate_signals(df_a, df_b, lookback, z_entrada, z_salida, hold_max, z_stop):
    _, _, _, z = _zscore(df_a, df_b, lookback)

    z = z.copy()
    z_prev = z.shift(1)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy(copy=True)
    z_prev_vals = z_prev.to_numpy(copy=True)

    entradas_largo_vals = entradas_largo.to_numpy(copy=True)
    salidas_largo_vals = salidas_largo.to_numpy(copy=True)
    entradas_corto_vals = entradas_corto.to_numpy(copy=True)
    salidas_corto_vals = salidas_corto.to_numpy(copy=True)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        zp = z_prev_vals[i]

        if np.isnan(zi) or np.isnan(zp):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        cruce_abajo = (zi < -z_entrada) and (zp >= -z_entrada)
        cruce_arriba = (zi > z_entrada) and (zp <= z_entrada)

        if posicion == 0:
            if cruce_abajo:
                entradas_largo_vals[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cruce_arriba:
                entradas_corto_vals[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if (abs(zi) < z_salida) or (barras_en_posicion >= hold_max) or (zi <= -z_stop):
                salidas_largo_vals[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if (abs(zi) < z_salida) or (barras_en_posicion >= hold_max) or (zi >= z_stop):
                salidas_corto_vals[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=z.index)
    salidas_largo = pd.Series(salidas_largo_vals, index=z.index)
    entradas_corto = pd.Series(entradas_corto_vals, index=z.index)
    salidas_corto = pd.Series(salidas_corto_vals, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto