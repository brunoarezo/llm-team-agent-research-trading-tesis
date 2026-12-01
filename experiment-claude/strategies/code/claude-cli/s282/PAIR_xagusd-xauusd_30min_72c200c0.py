import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (5, 40, "int"),
    "norm_lookback": (20, 150, "int"),
    "entry_s": (1.0, 3.5, "float"),
    "exit_s": (0.1, 1.2, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, k, norm_lookback, entry_s, exit_s, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(k))
    ret_b = np.log(close_b / close_b.shift(k))

    d = ret_a - ret_b
    desv = d.rolling(window=norm_lookback, min_periods=norm_lookback).std()
    s = d / desv

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["desv"] = desv
    out["s"] = s
    return out


def generate_signals(df_a, df_b, k, norm_lookback, entry_s, exit_s, hold_max):
    ind = indicators(df_a, df_b, k, norm_lookback, entry_s, exit_s, hold_max)
    s = ind["s"]
    n = len(s)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    s_vals = s.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        val = s_vals[i]

        if np.isnan(val):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if val < -entry_s:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif val > entry_s:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(val) < exit_s or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(val) < exit_s or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto