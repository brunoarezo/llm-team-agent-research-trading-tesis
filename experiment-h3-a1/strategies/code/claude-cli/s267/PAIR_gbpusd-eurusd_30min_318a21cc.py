import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (2, 12, "int"),
    "std_n": (20, 120, "int"),
    "disloc_k": (0.8, 3.0, "float"),
    "act_k": (1.2, 3.5, "float"),
    "hold_max": (4, 40, "int"),
}


def _ret_n(close, ret_n):
    return close / close.shift(ret_n) - 1.0


def indicators(df_a, df_b, ret_n, std_n, disloc_k, act_k, hold_max):
    # df_a = gbpusd, df_b = eurusd
    ret_a = _ret_n(df_a["close"], ret_n)
    ret_b = _ret_n(df_b["close"], ret_n)

    diff = ret_a - ret_b
    diff_std = diff.rolling(std_n, min_periods=std_n).std(ddof=0)

    vol_a = df_a["volume"]
    vol_sma_a = vol_a.rolling(std_n, min_periods=std_n).mean()
    act_ratio = vol_a / vol_sma_a

    z = diff / diff_std

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff"] = diff
    out["diff_std"] = diff_std
    out["z"] = z
    out["vol_a"] = vol_a
    out["vol_sma_a"] = vol_sma_a
    out["act_ratio"] = act_ratio
    return out


def generate_signals(df_a, df_b, ret_n, std_n, disloc_k, act_k, hold_max):
    ind = indicators(df_a, df_b, ret_n, std_n, disloc_k, act_k, hold_max)

    z = ind["z"]
    act_ratio = ind["act_ratio"]
    diff = ind["diff"]

    valid = z.notna() & act_ratio.notna()

    cheap = valid & (z < -disloc_k) & (act_ratio > act_k)
    expensive = valid & (z > disloc_k) & (act_ratio > act_k)

    entradas_largo = cheap & (~expensive)
    entradas_corto = expensive & (~cheap)

    n = len(df_a)
    idx = df_a.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    diff_vals = diff.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values
    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    in_long = False
    in_short = False
    bars_in_pos = 0
    prev_diff = np.nan

    for i in range(n):
        d = diff_vals[i]

        if in_long:
            bars_in_pos += 1
            crossed = (not np.isnan(prev_diff)) and (not np.isnan(d)) and (prev_diff < 0.0) and (d >= 0.0)
            if crossed or bars_in_pos >= hold_max:
                salidas_largo_vals[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            crossed = (not np.isnan(prev_diff)) and (not np.isnan(d)) and (prev_diff > 0.0) and (d <= 0.0)
            if crossed or bars_in_pos >= hold_max:
                salidas_corto_vals[i] = True
                in_short = False
                bars_in_pos = 0

        if not in_long and not in_short:
            if entradas_largo_vals[i]:
                in_long = True
                bars_in_pos = 0
            elif entradas_corto_vals[i]:
                in_short = True
                bars_in_pos = 0

        if not np.isnan(d):
            prev_diff = d

    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    # Asegurar exclusividad estricta entre las cuatro señales en la misma barra
    entradas_largo = entradas_largo & (~entradas_corto) & (~salidas_largo) & (~salidas_corto)
    entradas_corto = entradas_corto & (~salidas_largo) & (~salidas_corto)
    salidas_largo = salidas_largo & (~entradas_corto)
    salidas_corto = salidas_corto & (~entradas_largo)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto