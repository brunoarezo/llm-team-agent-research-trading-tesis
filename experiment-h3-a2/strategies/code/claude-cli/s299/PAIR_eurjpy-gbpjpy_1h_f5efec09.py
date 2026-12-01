import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "vol_n": (10, 100, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
}


def indicators(df_a, df_b, z_n, vol_n, vol_mult, z_in, z_out):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = (log_a - log_b).reindex(close_a.index.union(close_b.index)).dropna()
    r = r.loc[close_a.index.intersection(close_b.index)]

    r_mean = r.rolling(z_n, min_periods=z_n).mean()
    r_std = r.rolling(z_n, min_periods=z_n).std(ddof=0)
    z = (r - r_mean) / r_std

    r_diff = r.diff()
    vol = r_diff.rolling(vol_n, min_periods=vol_n).std(ddof=0)
    vol_median = vol.rolling(500, min_periods=vol_n).median()

    regime_ok = vol < (vol_mult * vol_median)

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["r_mean"] = r_mean
    out["r_std"] = r_std
    out["z"] = z
    out["vol"] = vol
    out["vol_median"] = vol_median
    out["regime_ok"] = regime_ok

    return out


def generate_signals(df_a, df_b, z_n, vol_n, vol_mult, z_in, z_out):
    ind = indicators(df_a, df_b, z_n, vol_n, vol_mult, z_in, z_out)
    z = ind["z"]
    regime_ok = ind["regime_ok"].fillna(False)

    z_prev = z.shift(1)

    valid = z.notna() & z_prev.notna()

    cross_down_in = valid & (z_prev >= -z_in) & (z < -z_in)
    cross_up_in = valid & (z_prev <= z_in) & (z > z_in)

    entradas_largo = cross_down_in & regime_ok
    entradas_corto = cross_up_in & regime_ok

    conflict = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflict
    entradas_corto = entradas_corto & ~conflict

    z_stop = z_in + 1.0

    cross_in_band_from_below = valid & (z_prev <= -z_out) & (z > -z_out)
    cross_in_band_from_above = valid & (z_prev >= z_out) & (z < z_out)

    salidas_largo = cross_in_band_from_below | (z.notna() & (z <= -z_stop))
    salidas_corto = cross_in_band_from_above | (z.notna() & (z >= z_stop))

    entradas_largo = entradas_largo.reindex(ind.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(ind.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(ind.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(ind.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto