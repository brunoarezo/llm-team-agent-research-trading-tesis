import numpy as np
import pandas as pd

PARAM_SPACE = {
    "entry_len": (10, 70, "int"),
    "exit_len": (3, 30, "int"),
    "min_slope_z": (0.0, 1.5, "float"),
}


def _spread(df_a, df_b):
    common_index = df_a.index.intersection(df_b.index)
    log_a = np.log(df_a.loc[common_index, "close"])
    log_b = np.log(df_b.loc[common_index, "close"])
    s = log_a - log_b
    return s


def indicators(df_a, df_b, entry_len, exit_len, min_slope_z):
    s = _spread(df_a, df_b)

    entry_upper = s.rolling(entry_len).max().shift(1)
    exit_lower = s.rolling(exit_len).min().shift(1)

    s_delta = s.diff()
    slope_std = s_delta.rolling(entry_len).std()
    s_lag = s.shift(entry_len)
    slope = s - s_lag
    slope_z = slope / slope_std.replace(0, np.nan)

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["entry_upper"] = entry_upper
    out["exit_lower"] = exit_lower
    out["slope"] = slope
    out["slope_std"] = slope_std
    out["slope_z"] = slope_z
    return out


def generate_signals(df_a, df_b, entry_len, exit_len, min_slope_z):
    ind = indicators(df_a, df_b, entry_len, exit_len, min_slope_z)

    s = ind["spread"]
    entry_upper = ind["entry_upper"]
    exit_lower = ind["exit_lower"]
    slope_z = ind["slope_z"]

    valid = s.notna() & entry_upper.notna() & exit_lower.notna() & slope_z.notna()

    cheap_break = (s > entry_upper) & (slope_z >= min_slope_z) & valid
    expensive_break = (s < exit_lower) & (slope_z <= -min_slope_z) & valid

    entradas_largo = cheap_break
    exits_largo = (s < exit_lower) & valid

    entradas_corto = expensive_break
    exits_corto = (s > entry_upper) & valid

    conflict = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflict
    entradas_corto = entradas_corto & ~conflict

    entradas_largo = entradas_largo.fillna(False)
    exits_largo = exits_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    exits_corto = exits_corto.fillna(False)

    return entradas_largo, exits_largo, entradas_corto, exits_corto