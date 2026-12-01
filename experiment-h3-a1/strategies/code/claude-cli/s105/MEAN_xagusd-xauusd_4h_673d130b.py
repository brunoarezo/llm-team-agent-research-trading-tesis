import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (5, 40, "int"),
    "k_rel": (1.3, 4.0, "float"),
    "ma_n": (20, 150, "int"),
    "band_k": (0.2, 2.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_ret, k_rel, ma_n, band_k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(df_a.index).ffill()

    ret_a = close_a / close_a.shift(n_ret) - 1.0
    ret_b = close_b / close_b.shift(n_ret) - 1.0

    ma = close_a.rolling(ma_n).mean()
    ret_1 = close_a.pct_change()
    std_ret = ret_1.rolling(ma_n).std()
    lower_band = ma - band_k * std_ret * close_a

    ratio_rel = ret_a / ret_b.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["close_a"] = close_a
    out["close_b"] = close_b
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["ratio_rel"] = ratio_rel
    out["ma"] = ma
    out["std_ret"] = std_ret
    out["lower_band"] = lower_band
    out["k_rel"] = k_rel
    out["hold_max"] = hold_max

    return out


def generate_signals(df_a, df_b, n_ret, k_rel, ma_n, band_k, hold_max):
    ind = indicators(df_a, df_b, n_ret, k_rel, ma_n, band_k, hold_max)

    close_a = ind["close_a"]
    ret_a = ind["ret_a"]
    ret_b = ind["ret_b"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]

    valid = ret_a.notna() & ret_b.notna() & ma.notna() & lower_band.notna()

    capitulacion_relativa = valid & (ret_b < 0) & (ret_a < k_rel * ret_b)
    precio_bajo_banda = close_a < lower_band

    entradas_largo = (capitulacion_relativa & precio_bajo_banda).fillna(False)

    cruce_arriba_ma = valid & (close_a > ma) & (close_a.shift(1) <= ma.shift(1))

    n = len(df_a)
    entradas_largo_arr = entradas_largo.to_numpy()
    cruce_arr = cruce_arriba_ma.fillna(False).to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if cruce_arr[i] or bars_in_pos >= hold_max:
                salidas_largo_arr[i] = True
                in_pos = False
                bars_in_pos = 0
        if not in_pos and entradas_largo_arr[i] and not salidas_largo_arr[i]:
            in_pos = True
            bars_in_pos = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)

    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    entradas_largo = entradas_largo & ~salidas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto