import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_base": (10, 80, "int"),
    "n_z": (48, 192, "int"),
    "z_entrada": (1.5, 2.5, "float"),
    "z_salida": (0.2, 1.2, "float"),
    "hold_max": (20, 200, "int"),
}


def _core(df_a, df_b, n_base, n_z, z_entrada, z_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    d = r - r.shift(n_base)

    mean_d = d.rolling(n_z, min_periods=n_z).mean()
    std_d = d.rolling(n_z, min_periods=n_z).std()

    z = (d - mean_d) / std_d.replace(0, np.nan)

    ret_a = log_a.diff()
    vol_a = ret_a.rolling(n_base, min_periods=n_base).std()

    z_stop = z_entrada + 2.0

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = r
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z"] = z
    out["vol_a"] = vol_a
    out["z_stop"] = z_stop
    return out


def indicators(df_a, df_b, n_base, n_z, z_entrada, z_salida, hold_max):
    return _core(df_a, df_b, n_base, n_z, z_entrada, z_salida, hold_max)


def generate_signals(df_a, df_b, n_base, n_z, z_entrada, z_salida, hold_max):
    ind = _core(df_a, df_b, n_base, n_z, z_entrada, z_salida, hold_max)
    idx = ind.index
    z = ind["z"]
    z_stop = ind["z_stop"]
    vol_a = ind["vol_a"]

    vol_pct = 0.85
    vol_threshold = vol_a.rolling(2000, min_periods=n_z).quantile(vol_pct)
    regime_ok = (vol_a < vol_threshold) & vol_threshold.notna()

    valid = z.notna() & regime_ok

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    raw_long_entry = valid & (z < -z_entrada)
    raw_short_entry = valid & (z > z_entrada)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    zstop_vals = z_stop.values
    long_entry_vals = raw_long_entry.values
    short_entry_vals = raw_short_entry.values
    valid_vals = valid.values

    el = np.zeros(len(idx), dtype=bool)
    xl = np.zeros(len(idx), dtype=bool)
    ec = np.zeros(len(idx), dtype=bool)
    xc = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        zv = z_vals[i]
        zsv = zstop_vals[i]

        if position == 0:
            if long_entry_vals[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif short_entry_vals[i]:
                position = -1
                bars_in_pos = 0
                ec[i] = True
        elif position == 1:
            bars_in_pos += 1
            exit_now = False
            if not np.isnan(zv):
                if abs(zv) < z_salida:
                    exit_now = True
                elif abs(zv) > zsv:
                    exit_now = True
            if bars_in_pos >= hold_max:
                exit_now = True
            if exit_now:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            exit_now = False
            if not np.isnan(zv):
                if abs(zv) < z_salida:
                    exit_now = True
                elif abs(zv) > zsv:
                    exit_now = True
            if bars_in_pos >= hold_max:
                exit_now = True
            if exit_now:
                xc[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(xl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(xc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto