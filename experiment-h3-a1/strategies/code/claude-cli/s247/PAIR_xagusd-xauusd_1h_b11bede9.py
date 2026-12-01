import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (5, 40, "int"),
    "vol_n": (10, 80, "int"),
    "z_n": (20, 150, "int"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (3, 60, "int"),
}


def _log_ret_n(close, ret_n):
    return np.log(close) - np.log(close.shift(ret_n))


def indicators(df_a, df_b, ret_n, vol_n, z_n, z_in, hold_max):
    close_ag = df_a["close"]
    close_au = df_b["close"]

    ret1_ag = np.log(close_ag) - np.log(close_ag.shift(1))
    ret1_au = np.log(close_au) - np.log(close_au.shift(1))

    r_ag = _log_ret_n(close_ag, ret_n)
    r_au = _log_ret_n(close_au, ret_n)

    vol_ag = ret1_ag.rolling(vol_n).std()
    vol_au = ret1_au.rolling(vol_n).std()
    beta = vol_ag / vol_au.replace(0.0, np.nan)

    d = r_ag - beta * r_au
    d_mean = d.rolling(z_n).mean()
    d_std = d.rolling(z_n).std()
    z = (d - d_mean) / d_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=close_ag.index)
    out["r_ag"] = r_ag
    out["r_au"] = r_au
    out["beta"] = beta
    out["d"] = d
    out["d_mean"] = d_mean
    out["d_std"] = d_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ret_n, vol_n, z_n, z_in, hold_max):
    ind = indicators(df_a, df_b, ret_n, vol_n, z_n, z_in, hold_max)
    z = ind["z"]
    index = z.index
    n = len(index)

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    z_vals = z.to_numpy()
    hold_max_eff = min(int(hold_max), 2 * int(ret_n) - 1)
    if hold_max_eff < 1:
        hold_max_eff = 1

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        z_prev = z_vals[i - 1] if i > 0 else np.nan

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            cross_zero = False
            if not np.isnan(z_prev):
                if position == 1 and (z_prev < 0.0) and (zi >= 0.0):
                    cross_zero = True
                elif position == -1 and (z_prev > 0.0) and (zi <= 0.0):
                    cross_zero = True

            time_exit = bars_in_pos >= hold_max_eff

            if cross_zero or time_exit:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto