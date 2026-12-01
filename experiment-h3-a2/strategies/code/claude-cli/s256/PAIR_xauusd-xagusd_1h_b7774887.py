import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_len": (5, 60, "int"),
    "vol_len": (10, 100, "int"),
    "d_in": (0.5, 3.0, "float"),
    "d_out": (0.0, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _norm_return(df, ret_len, vol_len):
    ret1 = df["close"].pct_change()
    vol = ret1.rolling(vol_len).std()
    cum_ret = df["close"].pct_change(ret_len)
    norm = cum_ret / vol
    return norm.replace([np.inf, -np.inf], np.nan)


def indicators(df_a, df_b, ret_len, vol_len, d_in, d_out, hold_max):
    norm_a = _norm_return(df_a, ret_len, vol_len)
    norm_b = _norm_return(df_b, ret_len, vol_len)

    idx = df_a.index.union(df_b.index)
    norm_a = norm_a.reindex(idx)
    norm_b = norm_b.reindex(idx)

    spread = norm_a - norm_b

    out = pd.DataFrame(index=idx)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["upper_in"] = d_in
    out["lower_in"] = -d_in
    out["upper_out"] = d_out
    out["lower_out"] = -d_out

    return out


def generate_signals(df_a, df_b, ret_len, vol_len, d_in, d_out, hold_max):
    ind = indicators(df_a, df_b, ret_len, vol_len, d_in, d_out, hold_max)
    spread = ind["spread"]
    n = len(spread)

    entradas_largo = pd.Series(False, index=spread.index)
    salidas_largo = pd.Series(False, index=spread.index)
    entradas_corto = pd.Series(False, index=spread.index)
    salidas_corto = pd.Series(False, index=spread.index)

    valid = spread.notna()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    spread_vals = spread.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        s = spread_vals[i]

        if position == 0:
            if s < -d_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif s > d_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if s >= -d_out or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if s <= d_out or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto