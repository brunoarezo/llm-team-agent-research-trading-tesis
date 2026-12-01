import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (3, 20, "int"),
    "m_vol": (50, 300, "int"),
    "k_entry": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_return_diff(df_a, df_b, n_ret):
    ret_a = df_a["close"].pct_change(n_ret)
    ret_b = df_b["close"].pct_change(n_ret)
    diff = ret_a - ret_b
    return diff


def indicators(df_a, df_b, n_ret, m_vol, k_entry, hold_max):
    diff = _spread_return_diff(df_a, df_b, n_ret)
    diff_std = diff.rolling(m_vol).std()
    diff_std_safe = diff_std.replace(0.0, np.nan)
    z = diff / diff_std_safe

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = df_a["close"].pct_change(n_ret)
    out["ret_b"] = df_b["close"].pct_change(n_ret)
    out["diff"] = diff
    out["diff_std"] = diff_std
    out["z"] = z
    out["upper"] = k_entry
    out["lower"] = -k_entry
    return out


def generate_signals(df_a, df_b, n_ret, m_vol, k_entry, hold_max):
    ind = indicators(df_a, df_b, n_ret, m_vol, k_entry, hold_max)
    diff = ind["diff"]
    z = ind["z"]

    index = df_a.index
    n = len(index)

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    valid = z.notna() & diff.notna()

    z_vals = z.values
    diff_vals = diff.values
    valid_vals = valid.values

    state = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    prev_diff = np.nan

    for i in range(n):
        v = valid_vals[i]
        zi = z_vals[i] if v else np.nan
        di = diff_vals[i] if v else np.nan

        if state == 0:
            if v:
                if zi < -k_entry:
                    entradas_largo.iloc[i] = True
                    state = 1
                    bars_in_pos = 0
                    prev_diff = di
                elif zi > k_entry:
                    entradas_corto.iloc[i] = True
                    state = -1
                    bars_in_pos = 0
                    prev_diff = di
        elif state == 1:
            bars_in_pos += 1
            cross_zero = (not np.isnan(prev_diff)) and (not np.isnan(di)) and (prev_diff < 0) and (di >= 0)
            if cross_zero or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_in_pos = 0
            if not np.isnan(di):
                prev_diff = di
        elif state == -1:
            bars_in_pos += 1
            cross_zero = (not np.isnan(prev_diff)) and (not np.isnan(di)) and (prev_diff > 0) and (di <= 0)
            if cross_zero or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0
            if not np.isnan(di):
                prev_diff = di

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto