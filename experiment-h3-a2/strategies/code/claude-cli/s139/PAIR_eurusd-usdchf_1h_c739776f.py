import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "min_vol": (0.0005, 0.01, "float"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, min_vol, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # r = log(eurusd) + log(usdchf) ~ log(eurchf) implicito (usdchf invertido)
    r = log_a + log_b

    media = r.rolling(window=lookback, min_periods=lookback).mean()
    desv = r.rolling(window=lookback, min_periods=lookback).std()

    z = (r - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["min_vol"] = min_vol
    out["amplitud_ok"] = desv > min_vol

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, min_vol, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, min_vol, hold_max)

    z = ind["z"]
    amplitud_ok = ind["amplitud_ok"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    amp_vals = amplitud_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        amp_i = amp_vals[i]

        if math.isnan(zi):
            continue

        if posicion == 0:
            if amp_i and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif amp_i and zi > entry_z:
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