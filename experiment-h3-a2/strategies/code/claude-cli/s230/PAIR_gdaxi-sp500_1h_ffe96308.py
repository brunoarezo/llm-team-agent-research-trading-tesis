import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_n": (2, 12, "int"),
    "std_n": (20, 150, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def _spread_z(df_a, df_b, ret_n, std_n):
    ret_a = df_a["close"].pct_change(ret_n)
    ret_b = df_b["close"].pct_change(ret_n)
    diff = ret_a - ret_b
    mean = diff.rolling(std_n, min_periods=std_n).mean()
    std = diff.rolling(std_n, min_periods=std_n).std()
    z = (diff - mean) / std.replace(0, np.nan)
    return ret_a, ret_b, diff, mean, std, z


def indicators(df_a, df_b, ret_n, std_n, z_in, z_out, hold_bars):
    ret_a, ret_b, diff, mean, std, z = _spread_z(df_a, df_b, ret_n, std_n)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff"] = diff
    out["diff_mean"] = mean
    out["diff_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ret_n, std_n, z_in, z_out, hold_bars):
    ind = indicators(df_a, df_b, ret_n, std_n, z_in, z_out, hold_bars)
    z = ind["zscore"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]

        if position == 0:
            if not np.isnan(zi):
                if zi < -z_in:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_trade = 0
                elif zi > z_in:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_now = False

            if not np.isnan(zi):
                if position == 1 and zi >= -z_out:
                    exit_now = True
                elif position == -1 and zi <= z_out:
                    exit_now = True

            if bars_in_trade >= hold_bars:
                exit_now = True

            if exit_now:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto