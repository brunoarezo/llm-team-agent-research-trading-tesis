import pandas as pd
import numpy as np

PARAM_SPACE = {
    "win_n": (4, 20, "int"),
    "vol_n": (100, 800, "int"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (4, 30, "int"),
}


def indicators(df_a, df_b, win_n, vol_n, z_in, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    diff_ret = (ret_a - ret_b).reindex(close_a.index)

    n_common = diff_ret.rolling(win_n).count()
    d = diff_ret.rolling(win_n).sum()

    sigma = d.rolling(vol_n).std()

    z = d / sigma

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff_ret"] = diff_ret
    out["d"] = d
    out["sigma"] = sigma
    out["z"] = z
    out["n_common"] = n_common

    return out


def generate_signals(df_a, df_b, win_n, vol_n, z_in, hold_max):
    ind = indicators(df_a, df_b, win_n, vol_n, z_in, hold_max)

    d = ind["d"]
    sigma = ind["sigma"]
    n_common = ind["n_common"]

    valid = (n_common >= win_n) & sigma.notna() & (sigma > 0) & d.notna()

    cheap = valid & (d < -z_in * sigma)   # spread barato -> largo (comprar A, vender B)
    expensive = valid & (d > z_in * sigma)  # spread caro -> corto (vender A, comprar B)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    d_vals = d.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values

    position = 0  # 0 = plano, 1 = largo, -1 = corto
    bars_in_pos = 0
    prev_d = np.nan

    for i in range(n):
        current_d = d_vals[i]

        if position == 1:
            bars_in_pos += 1
            cross_zero = (not np.isnan(prev_d)) and (not np.isnan(current_d)) and (prev_d < 0) and (current_d >= 0)
            if cross_zero or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            cross_zero = (not np.isnan(prev_d)) and (not np.isnan(current_d)) and (prev_d > 0) and (current_d <= 0)
            if cross_zero or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if cheap_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        if not np.isnan(current_d):
            prev_d = current_d

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto