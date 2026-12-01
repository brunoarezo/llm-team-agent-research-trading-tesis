import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (2, 12, "int"),
    "act_n": (10, 80, "int"),
    "act_gap": (0.3, 2.5, "float"),
    "d_in": (0.001, 0.02, "float"),
    "d_out": (0.0002, 0.008, "float"),
}


def indicators(df_a, df_b, ret_n, act_n, act_gap, d_in, d_out):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    r_a = close_a.pct_change(ret_n)
    r_b = close_b.pct_change(ret_n)

    act_a = vol_a / vol_a.rolling(act_n).mean()
    act_b = vol_b / vol_b.rolling(act_n).mean()

    act_diff = (act_a - act_b).abs()
    ret_diff = r_a - r_b

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["ret_diff"] = ret_diff
    out["act_a"] = act_a
    out["act_b"] = act_b
    out["act_diff"] = act_diff
    out["active_ok"] = act_diff > act_gap
    out["cheap"] = ret_diff < -d_in
    out["expensive"] = ret_diff > d_in
    out["revert"] = ret_diff.abs() < d_out
    return out


def generate_signals(df_a, df_b, ret_n, act_n, act_gap, d_in, d_out):
    ind = indicators(df_a, df_b, ret_n, act_n, act_gap, d_in, d_out)

    active_ok = ind["active_ok"].fillna(False)
    cheap = ind["cheap"].fillna(False)
    expensive = ind["expensive"].fillna(False)
    revert = ind["revert"].fillna(False)

    entradas_largo = active_ok & cheap
    entradas_corto = active_ok & expensive & (~entradas_largo)

    salidas_largo = revert
    salidas_corto = revert

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto