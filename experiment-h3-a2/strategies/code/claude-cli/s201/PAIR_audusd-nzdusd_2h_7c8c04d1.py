import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "anchor_win": (100, 600, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, z_win, anchor_win, z_in, z_out, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a / close_b)
    roll_mean = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    roll_std = log_ratio.rolling(window=z_win, min_periods=z_win).std()
    z_score = (log_ratio - roll_mean) / roll_std

    disp_median = roll_std.rolling(window=anchor_win, min_periods=anchor_win).median()
    disp_ok = roll_std > disp_median

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "z_score": z_score,
            "disp_median": disp_median,
            "disp_ok": disp_ok.astype(bool),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_win, anchor_win, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_win, anchor_win, z_in, z_out, hold_max)
    idx = ind.index

    long_cond = ((ind["z_score"] < -z_in) & ind["disp_ok"]).fillna(False).to_numpy()
    short_cond = ((ind["z_score"] > z_in) & ind["disp_ok"]).fillna(False).to_numpy()
    z_vals = ind["z_score"].to_numpy()

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if position == 0:
            if long_cond[i]:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif short_cond[i]:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            cross_back = (not np.isnan(zi)) and (zi >= -z_out)
            if cross_back or bars_in_pos >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            cross_back = (not np.isnan(zi)) and (zi <= z_out)
            if cross_back or bars_in_pos >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx, name="entries_long")
    exits_long = pd.Series(exits_long, index=idx, name="exits_long")
    entries_short = pd.Series(entries_short, index=idx, name="entries_short")
    exits_short = pd.Series(exits_short, index=idx, name="exits_short")

    return entries_long, exits_long, entries_short, exits_short