import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "anchor_n": (100, 500, "int"),
    "band_k": (1.5, 4.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, anchor_n, band_k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean_ratio = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    std_ratio = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    zscore = (log_ratio - mean_ratio) / std_ratio.replace(0, np.nan)

    anchor_mean = log_ratio.rolling(window=anchor_n, min_periods=anchor_n).mean()
    anchor_std = log_ratio.rolling(window=anchor_n, min_periods=anchor_n).std()
    anchor_dev = (log_ratio - anchor_mean) / anchor_std.replace(0, np.nan)
    in_band = anchor_dev.abs() <= band_k

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean_ratio"] = mean_ratio
    out["std_ratio"] = std_ratio
    out["zscore"] = zscore
    out["anchor_mean"] = anchor_mean
    out["anchor_std"] = anchor_std
    out["anchor_dev"] = anchor_dev
    out["in_band"] = in_band

    return out


def generate_signals(df_a, df_b, ventana, z_entry, anchor_n, band_k, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, anchor_n, band_k, hold_max)
    zscore = ind["zscore"]
    in_band = ind["in_band"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = zscore.notna() & in_band

    cheap = z_valid & (zscore < -z_entry)
    cross_up_zero = (zscore > 0) & (zscore.shift(1) <= 0) & zscore.notna() & zscore.shift(1).notna()

    position = 0  # 0 = plano, 1 = largo del spread
    bars_in_pos = 0

    z_vals = zscore.values
    cheap_vals = cheap.values
    cross_vals = cross_up_zero.values

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if cheap_vals[i]:
                entradas_largo_arr[i] = True
                position = 1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_signal = bool(cross_vals[i]) or (bars_in_pos >= hold_max)
            if exit_signal:
                salidas_largo_arr[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    # Estrategia direccional en un solo sentido del spread (ancla larga):
    # no se abren posiciones cortas del spread.
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto