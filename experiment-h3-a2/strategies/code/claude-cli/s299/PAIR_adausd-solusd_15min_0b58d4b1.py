import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (5, 60, "int"),
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def _common_frame(df_a, df_b, ret_n, z_win):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])

    r_a = log_a - log_a.shift(ret_n)
    r_b = log_b - log_b.shift(ret_n)

    d = r_a - r_b
    mean_d = d.rolling(z_win).mean()
    std_d = d.rolling(z_win).std()
    z = (d - mean_d) / std_d.replace(0, np.nan)

    vol_comb = a["volume"] + b["volume"]
    vol_med = vol_comb.rolling(z_win).median()

    out = pd.DataFrame(index=idx)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z"] = z
    out["vol_comb"] = vol_comb
    out["vol_med"] = vol_med
    return out


def indicators(df_a, df_b, ret_n, z_win, z_in, z_out, hold_max):
    return _common_frame(df_a, df_b, ret_n, z_win)


def generate_signals(df_a, df_b, ret_n, z_win, z_in, z_out, hold_max):
    ind = _common_frame(df_a, df_b, ret_n, z_win)
    z = ind["z"]
    vol_ok = ind["vol_comb"] > ind["vol_med"]

    idx = ind.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    vol_ok_vals = vol_ok.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if vol_ok_vals[i]:
                if zi < -z_in:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_in:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short