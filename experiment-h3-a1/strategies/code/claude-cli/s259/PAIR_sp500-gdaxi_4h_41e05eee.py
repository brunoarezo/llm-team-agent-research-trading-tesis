import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 120, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (3, 60, "int"),
}


def _common_frame(df_a, df_b, lookback):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    rs = log_a - log_a.shift(lookback)
    rg = log_b - log_b.shift(lookback)

    spread = rs - rg
    spread_mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    spread_std = spread.rolling(window=lookback, min_periods=lookback).std()

    z = (spread - spread_mean) / spread_std
    z = z.replace([np.inf, -np.inf], np.nan)

    return idx, ret_a, ret_b, spread, spread_mean, spread_std, z


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    idx, ret_a, ret_b, spread, spread_mean, spread_std, z = _common_frame(
        df_a, df_b, lookback
    )

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    idx, ret_a, ret_b, spread, spread_mean, spread_std, z = _common_frame(
        df_a, df_b, lookback
    )

    z_vals = z.tolist()
    ra_vals = ret_a.tolist()
    rb_vals = ret_b.tolist()
    n = len(idx)

    entries_long = [False] * n
    exits_long = [False] * n
    entries_short = [False] * n
    exits_short = [False] * n

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    hold = 0

    for i in range(n):
        zi = z_vals[i]
        rai = ra_vals[i]
        rbi = rb_vals[i]

        if zi is None or (isinstance(zi, float) and math.isnan(zi)):
            valid = False
        else:
            valid = True

        rai_valid = not (isinstance(rai, float) and math.isnan(rai))
        rbi_valid = not (isinstance(rbi, float) and math.isnan(rbi))

        long_cond = False
        short_cond = False
        if valid and rai_valid and rbi_valid:
            if zi < -entry_z and rai < 0.0 and rbi > 0.0:
                long_cond = True
            elif zi > entry_z and rai > 0.0 and rbi < 0.0:
                short_cond = True

        if state == 0:
            if long_cond:
                entries_long[i] = True
                state = 1
                hold = 0
            elif short_cond:
                entries_short[i] = True
                state = -1
                hold = 0
        elif state == 1:
            hold += 1
            exit_now = False
            if valid and abs(zi) < exit_z:
                exit_now = True
            elif hold >= hold_max:
                exit_now = True
            if exit_now:
                exits_long[i] = True
                state = 0
                hold = 0
        elif state == -1:
            hold += 1
            exit_now = False
            if valid and abs(zi) < exit_z:
                exit_now = True
            elif hold >= hold_max:
                exit_now = True
            if exit_now:
                exits_short[i] = True
                state = 0
                hold = 0

    entradas_largo = pd.Series(entries_long, index=idx, dtype=bool)
    salidas_largo = pd.Series(exits_long, index=idx, dtype=bool)
    entradas_corto = pd.Series(entries_short, index=idx, dtype=bool)
    salidas_corto = pd.Series(exits_short, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto