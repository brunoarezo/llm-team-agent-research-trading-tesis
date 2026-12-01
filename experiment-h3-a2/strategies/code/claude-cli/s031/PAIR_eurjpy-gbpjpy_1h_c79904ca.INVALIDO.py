import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_med": (20, 200, "int"),
    "n_vol": (10, 100, "int"),
    "k_ent": (1.0, 3.0, "float"),
    "k_sal": (0.1, 1.5, "float"),
    "hold_n": (5, 100, "int"),
}


def _compute_spread(df_a, df_b, n_med, n_vol):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    mu = s.rolling(window=n_med, min_periods=n_med).mean()

    ds = s.diff()
    sig_ds = ds.rolling(window=n_vol, min_periods=n_vol).std()
    sig = sig_ds * math.sqrt(n_med)

    eps = 1e-12
    z = (s - mu) / (sig + eps)

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["mu"] = mu
    out["sig"] = sig
    out["z"] = z

    return out.reindex(df_a.index)


def indicators(df_a, df_b, n_med, n_vol, k_ent, k_sal, hold_n):
    return _compute_spread(df_a, df_b, n_med, n_vol)


def generate_signals(df_a, df_b, n_med, n_vol, k_ent, k_sal, hold_n):
    ind = _compute_spread(df_a, df_b, n_med, n_vol)
    z_vals = ind["z"].values
    n = len(z_vals)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -k_ent:
                state = 1
                bars_in_pos = 0
                entradas_largo.iloc[i] = True
            elif zi > k_ent:
                state = -1
                bars_in_pos = 0
                entradas_corto.iloc[i] = True

        elif state == 1:
            bars_in_pos += 1
            if abs(zi) < k_sal or bars_in_pos >= hold_n:
                state = 0
                salidas_largo.iloc[i] = True

        elif state == -1:
            bars_in_pos += 1
            if abs(zi) < k_sal or bars_in_pos >= hold_n:
                state = 0
                salidas_corto.iloc[i] = True

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto