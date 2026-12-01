import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "beta_fija": (1.5, 2.5, "float"),
    "entry_k": (1.0, 3.0, "float"),
    "n_bars": (2, 12, "int"),
    "hold_max": (6, 48, "int"),
}


def _compute_core(df_a, df_b, lookback, beta_fija, n_bars):
    r_au = np.log(df_a["close"]).diff()
    r_ag = np.log(df_b["close"]).diff()

    resid = r_ag - beta_fija * r_au
    desv = resid.rolling(lookback, min_periods=lookback).std(ddof=0)

    x = resid / desv
    x = x.replace([np.inf, -np.inf], np.nan)

    x_acum = x.rolling(n_bars, min_periods=n_bars).sum()

    return r_au, r_ag, resid, desv, x, x_acum


def indicators(df_a, df_b, lookback, beta_fija, entry_k, n_bars, hold_max):
    r_au, r_ag, resid, desv, x, x_acum = _compute_core(df_a, df_b, lookback, beta_fija, n_bars)

    out = pd.DataFrame(index=df_a.index)
    out["r_au"] = r_au
    out["r_ag"] = r_ag
    out["resid"] = resid
    out["desv"] = desv
    out["x"] = x
    out["x_acum"] = x_acum
    out["entry_k"] = entry_k
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, lookback, beta_fija, entry_k, n_bars, hold_max):
    idx = df_a.index
    r_au, r_ag, resid, desv, x, x_acum = _compute_core(df_a, df_b, lookback, beta_fija, n_bars)

    valid = x_acum.notna()

    raw_long = (x_acum < -entry_k) & valid
    raw_short = (x_acum > entry_k) & valid

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    prev_sign = 0.0
    position = 0
    bars_in_pos = 0

    x_acum_vals = x_acum.to_numpy()
    raw_long_vals = raw_long.to_numpy()
    raw_short_vals = raw_short.to_numpy()
    valid_vals = valid.to_numpy()

    n = len(idx)
    for i in range(n):
        cur = x_acum_vals[i]
        is_valid = valid_vals[i]
        cross_zero = False

        if is_valid and not math.isnan(prev_sign):
            if prev_sign < 0 and cur >= 0:
                cross_zero = True
            elif prev_sign > 0 and cur <= 0:
                cross_zero = True

        if position != 0:
            bars_in_pos += 1
            exit_now = cross_zero or (bars_in_pos >= hold_max)
            if exit_now:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0 and is_valid:
            if raw_long_vals[i] and not raw_short_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i] and not raw_long_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        if is_valid:
            prev_sign = cur
        else:
            prev_sign = float("nan")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto