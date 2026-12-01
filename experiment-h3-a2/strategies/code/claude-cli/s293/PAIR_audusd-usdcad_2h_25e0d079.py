import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (10, 80, "int"),
    "n_ma": (10, 100, "int"),
    "n_z": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _zscore_prep(df, n_ma, n_vol):
    log_close = np.log(df["close"])
    log_ret = log_close.diff()
    ma = log_close.rolling(n_ma, min_periods=n_ma).mean()
    vol = log_ret.rolling(n_vol, min_periods=n_vol).std()
    x = (log_close - ma) / vol
    return x


def indicators(df_a, df_b, n_vol, n_ma, n_z, umbral_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    x_a = _zscore_prep(a, n_ma, n_vol)
    x_b = _zscore_prep(b, n_ma, n_vol)

    spread = x_a - x_b
    spread_ma = spread.rolling(n_z, min_periods=n_z).mean()
    spread_std = spread.rolling(n_z, min_periods=n_z).std()
    z = (spread - spread_ma) / spread_std

    out = pd.DataFrame(index=idx)
    out["x_a"] = x_a
    out["x_b"] = x_b
    out["spread"] = spread
    out["spread_ma"] = spread_ma
    out["spread_std"] = spread_std
    out["z"] = z
    out["umbral_z"] = umbral_z
    out["k_exit"] = umbral_z * 0.35
    return out


def generate_signals(df_a, df_b, n_vol, n_ma, n_z, umbral_z, hold_max):
    ind = indicators(df_a, df_b, n_vol, n_ma, n_z, umbral_z, hold_max)
    idx = ind.index
    z = ind["z"]
    k_exit = umbral_z * 0.35

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna()

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    valid_vals = valid.values

    entradas_largo_arr = np.zeros(len(idx), dtype=bool)
    salidas_largo_arr = np.zeros(len(idx), dtype=bool)
    entradas_corto_arr = np.zeros(len(idx), dtype=bool)
    salidas_corto_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not valid_vals[i]:
            continue
        zv = z_vals[i]

        if state == 1:
            bars_in_pos += 1
            if abs(zv) <= k_exit or bars_in_pos >= hold_max:
                salidas_largo_arr[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if abs(zv) <= k_exit or bars_in_pos >= hold_max:
                salidas_corto_arr[i] = True
                state = 0
                bars_in_pos = 0

        if state == 0:
            if zv < -umbral_z:
                entradas_largo_arr[i] = True
                state = 1
                bars_in_pos = 0
            elif zv > umbral_z:
                entradas_corto_arr[i] = True
                state = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto