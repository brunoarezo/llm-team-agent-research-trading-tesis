import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "vol_win": (10, 100, "int"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, vol_win, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    r_mean = r.rolling(z_win).mean()
    r_std = r.rolling(z_win).std()
    z = (r - r_mean) / r_std

    r_ret = r.diff()
    realized_vol = r_ret.rolling(vol_win).std()
    vol_median = realized_vol.rolling(500, min_periods=vol_win).median()
    regime_active = realized_vol > vol_median

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["r_mean"] = r_mean
    out["r_std"] = r_std
    out["z"] = z
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["regime_active"] = regime_active
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, vol_win, max_hold):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, vol_win, max_hold)
    z = ind["z"]
    regime_active = ind["regime_active"].fillna(False)

    valid = z.notna()

    long_condition = valid & regime_active & (z <= -z_entry)
    short_condition = valid & regime_active & (z >= z_entry)

    exit_condition = valid & (z.abs() <= z_exit)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    long_c = long_condition.values
    short_c = short_condition.values
    exit_c = exit_condition.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if long_c[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif short_c[i]:
                position = -1
                bars_in_pos = 0
                ec[i] = True
        elif position == 1:
            bars_in_pos += 1
            if exit_c[i] or bars_in_pos >= max_hold:
                sl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_c[i] or bars_in_pos >= max_hold:
                sc[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto