import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "q_calm": (0.5, 2.5, "float"),
}


def _common_log_ratio(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    r = np.log(close_a) - np.log(close_b)
    return idx, r, close_b


def indicators(df_a, df_b, ma_win, z_entry, z_exit, stop_z, q_calm):
    idx, r, close_b = _common_log_ratio(df_a, df_b)

    mean_r = r.rolling(ma_win, min_periods=ma_win).mean()
    std_r = r.rolling(ma_win, min_periods=ma_win).std()
    z = (r - mean_r) / std_r.replace(0.0, np.nan)

    ret_b = close_b.pct_change()
    vol_win = ma_win
    std_ret_b = ret_b.rolling(vol_win, min_periods=vol_win).std()
    calm = ret_b.abs() < (q_calm * std_ret_b)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = r
    out["mean_log_ratio"] = mean_r
    out["std_log_ratio"] = std_r
    out["z"] = z
    out["ret_b"] = ret_b
    out["std_ret_b"] = std_ret_b
    out["calm"] = calm
    return out


def generate_signals(df_a, df_b, ma_win, z_entry, z_exit, stop_z, q_calm):
    ind = indicators(df_a, df_b, ma_win, z_entry, z_exit, stop_z, q_calm)
    z = ind["z"]
    calm = ind["calm"].fillna(False)

    valid = z.notna()

    entradas_largo = valid & calm & (z < -z_entry)
    entradas_corto = valid & calm & (z > z_entry)

    salidas_largo = valid & ((z.abs() < z_exit) | (z > stop_z))
    salidas_corto = valid & ((z.abs() < z_exit) | (z < -stop_z))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto