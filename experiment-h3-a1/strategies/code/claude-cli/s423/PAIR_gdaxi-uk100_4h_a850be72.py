import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "vol_max": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _compute_core(df_a, df_b, z_lookback, vol_ref=200):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    mean = spread.rolling(window=z_lookback, min_periods=z_lookback).mean()
    std = spread.rolling(window=z_lookback, min_periods=z_lookback).std()

    zscore = (spread - mean) / std.replace(0.0, np.nan)

    long_term_vol = std.rolling(window=vol_ref, min_periods=max(10, vol_ref // 4)).mean()
    vol_ratio = std / long_term_vol.replace(0.0, np.nan)

    return spread, mean, std, zscore, vol_ratio


def indicators(df_a, df_b, z_lookback, z_entrada, z_salida, vol_max, hold_max):
    vol_ref = 200
    spread, mean, std, zscore, vol_ratio = _compute_core(df_a, df_b, z_lookback, vol_ref)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore
    out["vol_ratio"] = vol_ratio
    out["vol_ok"] = vol_ratio < vol_max
    return out


def generate_signals(df_a, df_b, z_lookback, z_entrada, z_salida, vol_max, hold_max):
    vol_ref = 200
    spread, mean, std, zscore, vol_ratio = _compute_core(df_a, df_b, z_lookback, vol_ref)

    valid = zscore.notna() & vol_ratio.notna()
    vol_ok = vol_ratio < vol_max

    raw_long_entry = (zscore < -z_entrada) & vol_ok & valid
    raw_short_entry = (zscore > z_entrada) & vol_ok & valid
    exit_band = (zscore.abs() <= z_salida) & valid

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    zscore_vals = zscore.to_numpy()
    raw_long_vals = raw_long_entry.to_numpy()
    raw_short_vals = raw_short_entry.to_numpy()
    exit_vals = exit_band.to_numpy()
    valid_vals = valid.to_numpy()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    long_entry_out = np.zeros(n, dtype=bool)
    long_exit_out = np.zeros(n, dtype=bool)
    short_entry_out = np.zeros(n, dtype=bool)
    short_exit_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                long_exit_out[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                short_exit_out[i] = True
                position = 0
                bars_in_pos = 0
        else:
            if raw_long_vals[i]:
                long_entry_out[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                short_entry_out[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(long_entry_out, index=df_a.index)
    salidas_largo = pd.Series(long_exit_out, index=df_a.index)
    entradas_corto = pd.Series(short_entry_out, index=df_a.index)
    salidas_corto = pd.Series(short_exit_out, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto