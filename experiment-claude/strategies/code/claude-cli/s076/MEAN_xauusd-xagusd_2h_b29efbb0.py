import numpy as np
import pandas as pd

PARAM_SPACE = {
    "look": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "trend_win": (5, 40, "int"),
    "max_trend": (1.0, 4.0, "float"),
}


def indicators(df_a, df_b, look, entry_z, exit_z, trend_win, max_trend):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    r = log_a - log_b
    media = r.rolling(look, min_periods=look).mean()
    desv = r.rolling(look, min_periods=look).std(ddof=0)
    z = (r - media) / desv.replace(0.0, np.nan)

    ret_trend = log_a - log_a.shift(trend_win)
    trend_std = ret_trend.rolling(look, min_periods=look).std(ddof=0)
    trend_z = ret_trend / trend_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ret_trend"] = ret_trend
    out["trend_std"] = trend_std
    out["trend_z"] = trend_z
    return out


def generate_signals(df_a, df_b, look, entry_z, exit_z, trend_win, max_trend):
    ind = indicators(df_a, df_b, look, entry_z, exit_z, trend_win, max_trend)
    z = ind["z"]
    trend_z = ind["trend_z"]

    valid = z.notna() & trend_z.notna()
    beta_ok = trend_z.abs() <= max_trend

    entradas_largo = valid & beta_ok & (z <= -entry_z)
    entradas_corto = valid & beta_ok & (z >= entry_z)

    salidas_largo = valid & (z >= -exit_z)
    salidas_corto = valid & (z <= exit_z)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto