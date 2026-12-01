import pandas as pd
import numpy as np

PARAM_SPACE = {
    "zwindow": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 300, "int"),
}


def _common_log_ratio(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    log_ratio = np.log(close_a / close_b)
    return idx, log_ratio


def indicators(df_a, df_b, zwindow, umbral_z=None, z_entry=None, z_exit=None, z_stop=None, hold_max=None):
    # umbral_z no se usa aqui (compatibilidad de firma con el contrato de ejemplo);
    # los parametros reales de esta estrategia son z_entry, z_exit, z_stop, hold_max.
    idx, log_ratio = _common_log_ratio(df_a, df_b)

    mean = log_ratio.rolling(window=zwindow, min_periods=zwindow).mean()
    std = log_ratio.rolling(window=zwindow, min_periods=zwindow).std()

    zscore = (log_ratio - mean) / std
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    vol_floor_window = max(zwindow * 3, 60)
    std_percentile = std.rolling(window=vol_floor_window, min_periods=zwindow).quantile(0.20)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["std_floor"] = std_percentile

    return out


def generate_signals(df_a, df_b, zwindow, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, zwindow)
    idx = ind.index

    z = ind["zscore"]
    z_prev = z.shift(1)
    std = ind["std"]
    std_floor = ind["std_floor"]

    vol_ok = (std > std_floor).fillna(False)
    valid = z.notna() & z_prev.notna() & vol_ok

    long_cross_in = valid & (z < -z_entry) & (z_prev >= -z_entry)
    short_cross_in = valid & (z > z_entry) & (z_prev <= z_entry)

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    long_in_vals = long_cross_in.to_numpy()
    short_in_vals = short_cross_in.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zi_is_nan = np.isnan(zi)

        if position == 0:
            if not zi_is_nan and long_in_vals[i]:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif not zi_is_nan and short_in_vals[i]:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            exit_now = False
            if not zi_is_nan:
                if zi >= -z_exit:
                    exit_now = True
                elif zi <= -z_stop:
                    exit_now = True
            if bars_in_pos >= hold_max:
                exit_now = True
            if exit_now:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            exit_now = False
            if not zi_is_nan:
                if zi <= z_exit:
                    exit_now = True
                elif zi >= z_stop:
                    exit_now = True
            if bars_in_pos >= hold_max:
                exit_now = True
            if exit_now:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto