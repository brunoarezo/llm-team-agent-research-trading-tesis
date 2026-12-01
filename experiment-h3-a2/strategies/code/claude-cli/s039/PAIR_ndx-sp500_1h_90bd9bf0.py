import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "n_act": (10, 100, "int"),
    "act_mult": (1.2, 4.0, "float"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.2, 1.5, "float"),
}


def indicators(df_a, df_b, n_z, n_act, act_mult, z_in, z_out):
    n_z = int(n_z)
    n_act = int(n_act)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    mean = spread.rolling(n_z, min_periods=n_z).mean()
    std = spread.rolling(n_z, min_periods=n_z).std(ddof=0)
    zscore = (spread - mean) / std.replace(0.0, np.nan)

    vol_a = df_a["volume"]
    vol_ma = vol_a.rolling(n_act, min_periods=n_act).mean()
    activity_ratio = vol_a / vol_ma.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["activity_ratio"] = activity_ratio
    out["act_mult"] = act_mult
    out["z_in"] = z_in
    out["z_out"] = z_out

    return out


def generate_signals(df_a, df_b, n_z, n_act, act_mult, z_in, z_out):
    ind = indicators(df_a, df_b, n_z, n_act, act_mult, z_in, z_out)

    z = ind["zscore"]
    act = ind["activity_ratio"]

    valid = z.notna() & act.notna()

    cheap_spread = (z < -z_in) & (act > act_mult) & valid
    expensive_spread = (z > z_in) & (act > act_mult) & valid

    exit_from_long = (z >= -z_out) & valid
    exit_from_short = (z <= z_out) & valid

    entradas_largo = cheap_spread & ~expensive_spread
    entradas_corto = expensive_spread & ~cheap_spread

    salidas_largo = exit_from_long
    salidas_corto = exit_from_short

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto