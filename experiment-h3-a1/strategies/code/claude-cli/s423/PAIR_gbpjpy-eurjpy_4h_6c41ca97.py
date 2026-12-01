import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 250, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _compute_spread(df_a, df_b, lookback):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desv = spread.rolling(window=lookback, min_periods=lookback).std(ddof=0)

    z = (spread - media) / desv.replace(0, np.nan)

    return spread, media, desv, z, idx


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    spread, media, desv, z, idx = _compute_spread(df_a, df_b, lookback)

    out = pd.DataFrame(index=idx)
    out["log_close_a"] = np.log(df_a.loc[idx, "close"])
    out["log_close_b"] = np.log(df_b.loc[idx, "close"])
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    spread, media, desv, z, idx = _compute_spread(df_a, df_b, lookback)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    estado = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if estado != 0:
                barras_en_pos += 1
            continue

        if estado == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto