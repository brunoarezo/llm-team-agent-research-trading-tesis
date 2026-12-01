import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.0, "float"),
    "act_win": (20, 150, "int"),
    "max_hold": (5, 30, "int"),
}


def _common(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx].sort_index()
    b = df_b.loc[idx].sort_index()
    return a, b


def indicators(df_a, df_b, z_win, z_in, z_out, act_win, max_hold):
    a, b = _common(df_a, df_b)

    spread = np.log(a["close"]) - np.log(b["close"])
    mean = spread.rolling(z_win, min_periods=z_win).mean()
    std = spread.rolling(z_win, min_periods=z_win).std()
    z = (spread - mean) / std.replace(0, np.nan)

    activity = a["volume"] + b["volume"]
    act_median = activity.rolling(act_win, min_periods=act_win).median()
    high_activity = activity > act_median

    out = pd.DataFrame(index=a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["activity"] = activity
    out["act_median"] = act_median
    out["high_activity"] = high_activity

    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, act_win, max_hold):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, act_win, max_hold)
    z = ind["z"]
    high_activity = ind["high_activity"].fillna(False)

    z_prev = z.shift(1)

    valid = z.notna() & z_prev.notna()

    cross_below_neg_in = valid & (z_prev >= -z_in) & (z < -z_in)
    cross_above_pos_in = valid & (z_prev <= z_in) & (z > z_in)

    entradas_largo = cross_below_neg_in & high_activity
    entradas_corto = cross_above_pos_in & high_activity

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    n = len(z)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    z_arr = z.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    z_stop = z_in + 1.5

    pos = 0  # 0 none, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        if pos != 0:
            bars_in_pos += 1
            zi = z_arr[i]
            zi_valid = not np.isnan(zi)

            exit_now = False
            if pos == 1:
                if entradas_largo_arr[i]:
                    pass
                if zi_valid and zi >= -z_out:
                    exit_now = True
                if zi_valid and zi > z_stop:
                    exit_now = True
            elif pos == -1:
                if zi_valid and zi <= z_out:
                    exit_now = True
                if zi_valid and zi < -z_stop:
                    exit_now = True

            if bars_in_pos >= max_hold:
                exit_now = True

            if exit_now:
                if pos == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                pos = 0
                bars_in_pos = 0

        if pos == 0:
            if entradas_largo_arr[i]:
                pos = 1
                bars_in_pos = 0
            elif entradas_corto_arr[i]:
                pos = -1
                bars_in_pos = 0

    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    entradas_largo = entradas_largo & ~salidas_largo & ~salidas_corto
    entradas_corto = entradas_corto & ~salidas_largo & ~salidas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto