import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_win": (5, 60, "int"),
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ret_win, z_win, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    common_idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[common_idx].sort_index()
    close_b = close_b.loc[common_idx].sort_index()

    valid = close_a.notna() & close_b.notna()
    close_a = close_a.where(valid)
    close_b = close_b.where(valid)

    ret_a = close_a.pct_change(ret_win)
    ret_b = close_b.pct_change(ret_win)

    d = ret_a - ret_b

    mean_d = d.rolling(z_win, min_periods=z_win).mean()
    std_d = d.rolling(z_win, min_periods=z_win).std(ddof=0)

    z = (d - mean_d) / std_d.replace(0, np.nan)

    out = pd.DataFrame(index=common_idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = d
    out["spread_mean"] = mean_d
    out["spread_std"] = std_d
    out["zscore"] = z
    out["valid"] = valid

    return out


def generate_signals(df_a, df_b, ret_win, z_win, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ret_win, z_win, z_entry, z_exit, hold_max)
    idx = ind.index
    z = ind["zscore"]
    valid = ind["valid"].fillna(False)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.values
    valid_vals = valid.values

    for i in range(len(idx)):
        zi = z_vals[i]
        vi = valid_vals[i]

        if not vi or np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
                if bars_in_pos >= hold_max:
                    if position == 1:
                        exits_long.iloc[i] = True
                    else:
                        exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            close_due_to_z = abs(zi) < z_exit
            close_due_to_hold = bars_in_pos >= hold_max

            if close_due_to_z or close_due_to_hold:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short