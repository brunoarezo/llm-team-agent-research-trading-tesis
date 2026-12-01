import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (10, 100, "int"),    # ventana de z-score de cada pata (log-precio)
    "lookback": (20, 200, "int"),    # ventana de anclaje del spread (media/std/zscore)
    "z_entry": (1.0, 3.0, "float"),  # umbral de entrada en zscore del spread
    "z_exit": (0.1, 1.5, "float"),   # umbral de salida (cruce hacia la media)
    "hold_max": (5, 60, "int"),      # barras máximas en la operación
}


def _core(df_a, df_b, z_window, lookback):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(a)
    log_b = np.log(b)

    mean_a = log_a.rolling(z_window, min_periods=z_window).mean()
    std_a = log_a.rolling(z_window, min_periods=z_window).std(ddof=0)
    mean_b = log_b.rolling(z_window, min_periods=z_window).mean()
    std_b = log_b.rolling(z_window, min_periods=z_window).std(ddof=0)

    z_a = (log_a - mean_a) / std_a.replace(0.0, np.nan)
    z_b = (log_b - mean_b) / std_b.replace(0.0, np.nan)

    spread = z_a - z_b

    spread_mean = spread.rolling(lookback, min_periods=lookback).mean()
    spread_std = spread.rolling(lookback, min_periods=lookback).std(ddof=0)
    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    disp_window = lookback * 2
    std_median = spread_std.rolling(disp_window, min_periods=disp_window).median()
    disp_ratio = spread_std / std_median.replace(0.0, np.nan)
    disp_ok = disp_ratio > 1.0  # exige dispersion por encima de su propia mediana reciente

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["std_median"] = std_median
    out["disp_ratio"] = disp_ratio
    out["disp_ok"] = disp_ok
    return out.reindex(df_a.index)


def indicators(df_a, df_b, z_window, lookback, z_entry, z_exit, hold_max):
    return _core(df_a, df_b, z_window, lookback)


def generate_signals(df_a, df_b, z_window, lookback, z_entry, z_exit, hold_max):
    ind = _core(df_a, df_b, z_window, lookback)
    idx = ind.index

    zscore = ind["zscore"]
    disp_ok = ind["disp_ok"]

    long_entry = pd.Series(False, index=idx)
    short_entry = pd.Series(False, index=idx)
    long_exit = pd.Series(False, index=idx)
    short_exit = pd.Series(False, index=idx)

    valid = zscore.notna()

    z_vals = zscore.values
    disp_vals = disp_ok.values
    valid_vals = valid.values

    position = 0  # 0 = flat, 1 = largo el spread (compra A / vende B), -1 = corto el spread
    bars_in_trade = 0

    for i in range(len(idx)):
        if not valid_vals[i]:
            continue
        z = z_vals[i]
        d = bool(disp_vals[i])

        if position == 0:
            if z < -z_entry and d:
                position = 1
                bars_in_trade = 0
                long_entry.iloc[i] = True
            elif z > z_entry and d:
                position = -1
                bars_in_trade = 0
                short_entry.iloc[i] = True
        elif position == 1:
            bars_in_trade += 1
            if abs(z) < z_exit or bars_in_trade >= hold_max:
                long_exit.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if abs(z) < z_exit or bars_in_trade >= hold_max:
                short_exit.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return long_entry, long_exit, short_entry, short_exit