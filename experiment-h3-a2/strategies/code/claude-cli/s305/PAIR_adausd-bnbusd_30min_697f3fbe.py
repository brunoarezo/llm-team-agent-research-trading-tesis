import pandas as pd
import numpy as np

PARAM_SPACE = {
    "win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (20, 300, "int"),
}


def _spread_z(df_a, df_b, win):
    close_a = df_a["close"]
    close_b = df_b["close"]
    s = np.log(close_a) - np.log(close_b)
    mean = s.rolling(win, min_periods=win).mean()
    std = s.rolling(win, min_periods=win).std()
    z = (s - mean) / std
    med_std = std.rolling(win * 4, min_periods=win * 4).median()
    return s, mean, std, z, med_std


def indicators(df_a, df_b, win, z_in, z_out, hold_max):
    s, mean, std, z, med_std = _spread_z(df_a, df_b, win)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["z"] = z
    out["std_median"] = med_std
    out["active"] = (std > med_std).astype(float)
    return out


def generate_signals(df_a, df_b, win, z_in, z_out, hold_max):
    s, mean, std, z, med_std = _spread_z(df_a, df_b, win)
    idx = df_a.index
    n = len(idx)

    active = std > med_std
    valid = z.notna() & active

    long_entry_cond = valid & (z <= -z_in)
    short_entry_cond = valid & (z >= z_in)
    exit_cond_z = z.notna() & (z.abs() <= z_out)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    lc = long_entry_cond.values
    sc = short_entry_cond.values
    ec = exit_cond_z.values

    for i in range(n):
        if position == 0:
            if lc[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif sc[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if ec[i] or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if ec[i] or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short