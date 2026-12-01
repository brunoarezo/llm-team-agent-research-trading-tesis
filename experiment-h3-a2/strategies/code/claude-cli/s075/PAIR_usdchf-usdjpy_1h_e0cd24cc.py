import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_z": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "disp_max": (1.2, 4.0, "float"),
    "hold_max": (10, 300, "int"),
    "disp_lookback": (100, 800, "int"),
}


def _residual_and_zscore(df_a, df_b, lookback_z, disp_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    residual = log_a - log_b

    mean_res = residual.rolling(lookback_z, min_periods=lookback_z).mean()
    std_res = residual.rolling(lookback_z, min_periods=lookback_z).std()
    zscore = (residual - mean_res) / std_res.replace(0.0, np.nan)

    # Dispersión: desviación estándar reciente del residuo comparada con
    # su mediana histórica (expanding, solo con datos pasados/actuales).
    disp_median = std_res.expanding(min_periods=disp_lookback).median()

    return residual, mean_res, std_res, zscore, disp_median


def indicators(df_a, df_b, lookback_z, entry_z, disp_max, hold_max, disp_lookback):
    residual, mean_res, std_res, zscore, disp_median = _residual_and_zscore(
        df_a, df_b, lookback_z, disp_lookback
    )

    disp_ratio = std_res / disp_median.replace(0.0, np.nan)
    disp_ok = disp_ratio <= disp_max

    out = pd.DataFrame(index=df_a.index)
    out["residual"] = residual
    out["mean_res"] = mean_res
    out["std_res"] = std_res
    out["zscore"] = zscore
    out["disp_median"] = disp_median
    out["disp_ratio"] = disp_ratio
    out["disp_ok"] = disp_ok
    return out


def generate_signals(df_a, df_b, lookback_z, entry_z, disp_max, hold_max, disp_lookback):
    ind = indicators(df_a, df_b, lookback_z, entry_z, disp_max, hold_max, disp_lookback)
    zscore = ind["zscore"]
    disp_ok = ind["disp_ok"].fillna(False)

    valid = zscore.notna() & disp_ok

    raw_long_entry = valid & (zscore < -entry_z)
    raw_short_entry = valid & (zscore > entry_z)

    exit_band = zscore.abs() < 0.4
    disp_broken = ~disp_ok

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = zscore.to_numpy()
    exit_band_vals = exit_band.to_numpy()
    disp_broken_vals = disp_broken.to_numpy()
    raw_long_vals = raw_long_entry.to_numpy()
    raw_short_vals = raw_short_entry.to_numpy()

    long_entry_arr = np.zeros(n, dtype=bool)
    long_exit_arr = np.zeros(n, dtype=bool)
    short_entry_arr = np.zeros(n, dtype=bool)
    short_exit_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if np.isnan(z_vals[i]):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 1:
            bars_in_pos += 1
            should_exit = exit_band_vals[i] or disp_broken_vals[i] or bars_in_pos >= hold_max
            if should_exit:
                long_exit_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            should_exit = exit_band_vals[i] or disp_broken_vals[i] or bars_in_pos >= hold_max
            if should_exit:
                short_exit_arr[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if raw_long_vals[i] and not raw_short_vals[i]:
                long_entry_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i] and not raw_long_vals[i]:
                short_entry_arr[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(long_entry_arr, index=zscore.index)
    salidas_largo = pd.Series(long_exit_arr, index=zscore.index)
    entradas_corto = pd.Series(short_entry_arr, index=zscore.index)
    salidas_corto = pd.Series(short_exit_arr, index=zscore.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto