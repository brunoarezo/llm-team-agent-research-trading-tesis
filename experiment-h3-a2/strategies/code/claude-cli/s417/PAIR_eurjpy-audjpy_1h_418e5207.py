import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 220, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 0.75, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ratio = (log_a - log_b).dropna()
    ratio = ratio.reindex(df_a.index)

    media = ratio.rolling(window=lookback, min_periods=lookback).mean()
    desvio = ratio.rolling(window=lookback, min_periods=lookback).std(ddof=0)

    zscore = (ratio - media) / desvio.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max)
    z = ind["zscore"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -exit_z or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= exit_z or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto