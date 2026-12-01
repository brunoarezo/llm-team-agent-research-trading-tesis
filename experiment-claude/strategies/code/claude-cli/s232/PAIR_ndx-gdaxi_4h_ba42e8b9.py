import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (30, 250, "int"),
    "z_in": (1.0, 3.0, "float"),
    "vol_cap": (1.2, 4.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _log_spread(df_a, df_b, z_n):
    norm_a = df_a["close"] / df_a["close"].shift(z_n)
    norm_b = df_b["close"] / df_b["close"].shift(z_n)
    spread = np.log(norm_a) - np.log(norm_b)
    return spread


def indicators(df_a, df_b, z_n, z_in, vol_cap, hold_max):
    spread = _log_spread(df_a, df_b, z_n)

    mean = spread.rolling(z_n).mean()
    std = spread.rolling(z_n).std()
    z = (spread - mean) / std

    ret = spread.diff()
    real_vol = ret.rolling(z_n).std()
    vol_median = real_vol.rolling(z_n).median()
    vol_ratio = real_vol / vol_median

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["real_vol"] = real_vol
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, z_n, z_in, vol_cap, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, vol_cap, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ratio"] <= vol_cap

    valid = z.notna() & vol_ok

    raw_long = valid & (z < -z_in)
    raw_short = valid & (z > z_in)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    raw_long_vals = raw_long.values
    raw_short_vals = raw_short.values

    position = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        exit_l = False
        exit_s = False

        if position == 1:
            bars_in_pos += 1
            if np.isnan(zi):
                exit_l = True
            elif zi >= 0 or bars_in_pos >= hold_max:
                exit_l = True
        elif position == -1:
            bars_in_pos += 1
            if np.isnan(zi):
                exit_s = True
            elif zi <= 0 or bars_in_pos >= hold_max:
                exit_s = True

        if exit_l:
            salidas_largo.iloc[i] = True
            position = 0
            bars_in_pos = 0
        elif exit_s:
            salidas_corto.iloc[i] = True
            position = 0
            bars_in_pos = 0

        if position == 0:
            if raw_long_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto