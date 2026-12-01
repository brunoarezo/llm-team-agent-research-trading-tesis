import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "disp_lookback_mult": (2, 8, "int"),
}


def _spread_stats(df_a, df_b, lookback, disp_lookback_mult):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b

    m = s.rolling(window=lookback, min_periods=lookback).mean().shift(1)
    d = s.rolling(window=lookback, min_periods=lookback).std().shift(1)

    z = (s - m) / d

    disp_window = int(lookback * disp_lookback_mult)
    d_median = d.rolling(window=disp_window, min_periods=disp_window).median()

    return s, m, d, z, d_median


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, disp_lookback_mult):
    s, m, d, z, d_median = _spread_stats(df_a, df_b, lookback, disp_lookback_mult)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media_spread"] = m
    out["desv_spread"] = d
    out["z_score"] = z
    out["desv_mediana"] = d_median
    out["dispersion_suficiente"] = d > d_median
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, disp_lookback_mult):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, disp_lookback_mult)
    z = ind["z_score"]
    disp_ok = ind["dispersion_suficiente"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & disp_ok

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    valid_vals = valid.values

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if position == 0:
            if vi and zi <= -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vi and zi >= z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            exit_reversion = (not math.isnan(zi)) and (abs(zi) <= z_exit)
            exit_time = bars_in_pos >= hold_max
            if exit_reversion or exit_time:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            exit_reversion = (not math.isnan(zi)) and (abs(zi) <= z_exit)
            exit_time = bars_in_pos >= hold_max
            if exit_reversion or exit_time:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto