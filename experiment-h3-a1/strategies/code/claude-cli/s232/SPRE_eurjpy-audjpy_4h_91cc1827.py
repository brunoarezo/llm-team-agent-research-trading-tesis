import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "vol_n": (10, 60, "int"),
    "vol_long": (80, 400, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.2, 1.2, "float"),
}


def _spread_and_z(df_a, df_b, z_n):
    close_a = df_a["close"]
    close_b = df_b["close"]
    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(z_n, min_periods=z_n).mean()
    std = spread.rolling(z_n, min_periods=z_n).std(ddof=0)
    eps = 1e-12
    z = (spread - mean) / (std + eps)
    return spread, mean, std, z


def indicators(df_a, df_b, z_n, vol_n, vol_long, z_in, z_out):
    spread, mean, std, z = _spread_and_z(df_a, df_b, z_n)

    spread_ret = spread.diff()
    realized_vol = spread_ret.rolling(vol_n, min_periods=vol_n).std(ddof=0)
    vol_median_long = realized_vol.rolling(vol_long, min_periods=vol_long).median()
    stress_regime = realized_vol > vol_median_long

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["z"] = z
    out["spread_ret"] = spread_ret
    out["realized_vol"] = realized_vol
    out["vol_median_long"] = vol_median_long
    out["stress_regime"] = stress_regime
    return out


def generate_signals(df_a, df_b, z_n, vol_n, vol_long, z_in, z_out):
    ind = indicators(df_a, df_b, z_n, vol_n, vol_long, z_in, z_out)
    z = ind["z"]
    stress = ind["stress_regime"].fillna(False)

    valid = z.notna() & ind["realized_vol"].notna() & ind["vol_median_long"].notna()

    cheap = (z < -z_in) & stress & valid
    expensive = (z > z_in) & stress & valid

    entradas_largo = cheap & ~expensive
    entradas_corto = expensive & ~cheap

    exit_reversion = z.abs() < z_out

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = exit_reversion.fillna(False)
    salidas_corto = exit_reversion.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto