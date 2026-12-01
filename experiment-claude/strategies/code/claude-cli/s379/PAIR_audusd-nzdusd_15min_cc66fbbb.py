import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (100, 600, "int"),
    "entry_z": (1.5, 4.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "max_hold": (20, 400, "int"),
}


def _spread_stats(df_a, df_b, lookback):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    media = log_ratio.rolling(window=lookback, min_periods=lookback).mean()
    std = log_ratio.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    z = (log_ratio - media) / std.replace(0.0, np.nan)
    return log_ratio, media, std, z


def indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold):
    log_ratio, media, std, z = _spread_stats(df_a, df_b, lookback)
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media_larga"] = media
    out["std_larga"] = std
    out["z_score"] = z
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, max_hold):
    _, _, _, z = _spread_stats(df_a, df_b, lookback)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
                if barras_en_pos >= max_hold:
                    if posicion == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            continue

        if posicion == 0:
            if zi <= -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -exit_z or barras_en_pos >= max_hold:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= exit_z or barras_en_pos >= max_hold:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto