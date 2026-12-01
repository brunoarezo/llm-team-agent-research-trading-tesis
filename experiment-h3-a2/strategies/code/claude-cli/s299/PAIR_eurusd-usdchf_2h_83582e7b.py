import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 80, "int"),
    "vol_win": (10, 100, "int"),
}


def indicators(df_a, df_b, z_win, z_in, z_out, hold_max, vol_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a + log_b

    mean = spread.rolling(z_win, min_periods=z_win).mean()
    std = spread.rolling(z_win, min_periods=z_win).std()
    z = (spread - mean) / std

    roll_vol = spread.rolling(vol_win, min_periods=vol_win).std()
    vol_rank = roll_vol.rolling(250, min_periods=vol_win).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["roll_vol"] = roll_vol
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, hold_max, vol_win):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, hold_max, vol_win)
    z = ind["z"]
    vol_rank = ind["vol_rank"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    vol_vals = vol_rank.values

    vol_ok = ~np.isnan(vol_vals) & (vol_vals < 0.9)
    z_valid = ~np.isnan(z_vals)

    raw_long_entry = z_valid & vol_ok & (z_vals < -z_in)
    raw_short_entry = z_valid & vol_ok & (z_vals > z_in)
    raw_exit = z_valid & (np.abs(z_vals) < z_out)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            if raw_long_entry[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_entry[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if raw_exit[i] or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if raw_exit[i] or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short