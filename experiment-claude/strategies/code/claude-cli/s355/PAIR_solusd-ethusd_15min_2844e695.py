import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_len": (4, 40, "int"),
    "std_len": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _resid(df_a, df_b, ret_len):
    close_a = df_a["close"]
    close_b = df_b["close"]
    log_a = np.log(close_a)
    log_b = np.log(close_b)
    ret_a = log_a - log_a.shift(ret_len)
    ret_b = log_b - log_b.shift(ret_len)
    resid = (ret_b - ret_a).reindex(df_a.index)
    return resid


def indicators(df_a, df_b, ret_len, std_len, z_in, hold_max):
    resid = _resid(df_a, df_b, ret_len)
    std = resid.rolling(std_len).std()
    z = resid / std

    out = pd.DataFrame(index=df_a.index)
    out["resid"] = resid
    out["std"] = std
    out["z"] = z
    out["upper"] = z_in
    out["lower"] = -z_in
    return out


def generate_signals(df_a, df_b, ret_len, std_len, z_in, hold_max):
    ind = indicators(df_a, df_b, ret_len, std_len, z_in, hold_max)
    z = ind["z"]

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)

        enter_long = False
        enter_short = False
        exit_long = False
        exit_short = False

        if position == 0:
            if valid:
                if zi < -z_in:
                    enter_long = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_in:
                    enter_short = True
                    position = -1
                    bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if valid and (zi >= 0.0 or zi > z_in):
                exit_long = True
                position = 0
                bars_in_pos = 0
            elif bars_in_pos >= hold_max:
                exit_long = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if valid and (zi <= 0.0 or zi < -z_in):
                exit_short = True
                position = 0
                bars_in_pos = 0
            elif bars_in_pos >= hold_max:
                exit_short = True
                position = 0
                bars_in_pos = 0

        entries_long.iloc[i] = enter_long
        exits_long.iloc[i] = exit_long
        entries_short.iloc[i] = enter_short
        exits_short.iloc[i] = exit_short

    return entries_long, exits_long, entries_short, exits_short