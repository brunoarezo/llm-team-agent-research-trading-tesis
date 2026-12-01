import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (20, 150, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "pctl_min": (0.1, 0.9, "float"),
    "hold_max": (5, 60, "int"),
}


def _rolling_percentile(series, window):
    def _pct_rank(x):
        last = x[-1]
        return (x <= last).mean()

    return series.rolling(window=window, min_periods=window).apply(_pct_rank, raw=True)


def indicators(df_a, df_b, n_z, z_in, z_out, pctl_min, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a_close = df_a["close"].reindex(idx)
    b_close = df_b["close"].reindex(idx)

    ratio = a_close / b_close
    sma = ratio.rolling(window=n_z, min_periods=n_z).mean()
    std = ratio.rolling(window=n_z, min_periods=n_z).std(ddof=0)
    z = (ratio - sma) / std

    pctl_window = n_z * 4
    std_percentile = _rolling_percentile(std, pctl_window)

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["sma_ratio"] = sma
    out["std_ratio"] = std
    out["z"] = z
    out["std_percentile"] = std_percentile
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, pctl_min, hold_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, pctl_min, hold_max)
    idx = ind.index
    n = len(idx)

    valid = (ind["z"].notna() & ind["std_percentile"].notna()).values
    z_v = ind["z"].values
    pctl_v = ind["std_percentile"].values

    long_entry_raw = valid & (z_v < -z_in) & (pctl_v > pctl_min)
    short_entry_raw = valid & (z_v > z_in) & (pctl_v > pctl_min)
    long_exit_raw = valid & (z_v > -z_out)
    short_exit_raw = valid & (z_v < z_out)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0
    bars_held = 0

    for i in range(n):
        if state == 0:
            if long_entry_raw[i]:
                entradas_largo[i] = True
                state = 1
                bars_held = 0
            elif short_entry_raw[i]:
                entradas_corto[i] = True
                state = -1
                bars_held = 0
        elif state == 1:
            bars_held += 1
            if long_exit_raw[i] or bars_held >= hold_max:
                salidas_largo[i] = True
                state = 0
                bars_held = 0
        elif state == -1:
            bars_held += 1
            if short_exit_raw[i] or bars_held >= hold_max:
                salidas_corto[i] = True
                state = 0
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto