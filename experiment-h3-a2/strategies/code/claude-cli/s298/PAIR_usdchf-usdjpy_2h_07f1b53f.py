import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_window": (30, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "vol_median_window": (100, 300, "int"),
    "hold_max": (10, 80, "int"),
}


def _build_spread(df_a, df_b, lookback):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    cum_ret_a = ret_a.rolling(lookback).sum()
    cum_ret_b = ret_b.rolling(lookback).sum()

    std_a = ret_a.rolling(lookback).std()
    std_b = ret_b.rolling(lookback).std()

    norm_a = cum_ret_a / std_a
    norm_b = cum_ret_b / std_b

    spread = norm_a - norm_b
    return spread, std_a, std_b


def indicators(df_a, df_b, lookback, z_window, z_entry, vol_median_window, hold_max):
    spread, std_a, std_b = _build_spread(df_a, df_b, lookback)

    spread_mean = spread.rolling(z_window).mean()
    spread_std = spread.rolling(z_window).std()
    zscore = (spread - spread_mean) / spread_std

    std_a_median = std_a.rolling(vol_median_window).median()
    std_b_median = std_b.rolling(vol_median_window).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["std_a"] = std_a
    out["std_b"] = std_b
    out["std_a_median"] = std_a_median
    out["std_b_median"] = std_b_median
    out["calm_regime"] = (std_a < std_a_median) & (std_b < std_b_median)
    return out


def generate_signals(df_a, df_b, lookback, z_window, z_entry, vol_median_window, hold_max):
    ind = indicators(df_a, df_b, lookback, z_window, z_entry, vol_median_window, hold_max)

    z = ind["zscore"]
    calm = ind["calm_regime"]

    valid = z.notna() & calm.notna()

    cheap = (z < -z_entry) & calm & valid
    expensive = (z > z_entry) & calm & valid

    z_prev = z.shift(1)
    cross_zero = (z_prev.notna()) & (z.notna()) & (
        ((z_prev < 0) & (z >= 0)) | ((z_prev > 0) & (z <= 0))
    )

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_trade = 0

    cheap_vals = cheap.to_numpy()
    expensive_vals = expensive.to_numpy()
    cross_vals = cross_zero.to_numpy()

    entradas_largo_vals = entradas_largo.to_numpy().copy()
    salidas_largo_vals = salidas_largo.to_numpy().copy()
    entradas_corto_vals = entradas_corto.to_numpy().copy()
    salidas_corto_vals = salidas_corto.to_numpy().copy()

    for i in range(n):
        if position == 0:
            if cheap_vals[i]:
                entradas_largo_vals[i] = True
                position = 1
                bars_in_trade = 0
            elif expensive_vals[i]:
                entradas_corto_vals[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if cross_vals[i] or bars_in_trade >= hold_max:
                salidas_largo_vals[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if cross_vals[i] or bars_in_trade >= hold_max:
                salidas_corto_vals[i] = True
                position = 0
                bars_in_trade = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_vals, index=df_a.index)
    entradas_corto = pd.Series(entradas_corto_vals, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto_vals, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto