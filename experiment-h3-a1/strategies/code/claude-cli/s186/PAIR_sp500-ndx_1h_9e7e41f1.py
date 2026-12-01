import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 20, "int"),
    "lookback": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, k, lookback, z_in, hold_max):
    k = int(k)
    lookback = int(lookback)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    # diferencial de retornos acumulados en las ultimas k barras (innovacion, no nivel)
    diff_ret = ret_a - ret_b
    d = diff_ret.rolling(window=k, min_periods=k).sum()

    # volatilidad de ese mismo diferencial acumulado, sobre una ventana mas larga
    vol = d.rolling(window=lookback, min_periods=lookback).std()

    z = d / vol

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["vol"] = vol
    out["z"] = z
    return out


def generate_signals(df_a, df_b, k, lookback, z_in, hold_max):
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, k, lookback, z_in, hold_max)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if zi >= 0.0 or bars_in_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if zi <= 0.0 or bars_in_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto