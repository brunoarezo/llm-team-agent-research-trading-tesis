import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_media": (10, 100, "int"),
    "k_entrada": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df_a, df_b, n_media, k_entrada, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media_spread = spread.rolling(n_media, min_periods=n_media).mean()
    desviacion = spread - media_spread

    tr_a = _true_range(df_a)
    tr_b = _true_range(df_b)
    atr_a = tr_a.rolling(n_media, min_periods=n_media).mean()
    atr_b = tr_b.rolling(n_media, min_periods=n_media).mean()

    vol_norm = (atr_a / df_a["close"] + atr_b / df_b["close"]) / 2.0

    z = desviacion / vol_norm

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media_spread"] = media_spread
    out["desviacion"] = desviacion
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["vol_normalizacion"] = vol_norm
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_media, k_entrada, hold_max):
    ind = indicators(df_a, df_b, n_media, k_entrada, hold_max)
    z = ind["z"].values

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_position = 0

    for i in range(n):
        zi = z[i]
        if math.isnan(zi):
            continue

        if position == 0:
            if zi < -k_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zi > k_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_position = 0

        elif position == 1:
            bars_in_position += 1
            if zi >= 0.0 or bars_in_position >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_position = 0

        elif position == -1:
            bars_in_position += 1
            if zi <= 0.0 or bars_in_position >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto