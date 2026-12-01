import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "mov_n": (5, 40, "int"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, ma_n, entry_z, mov_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    spread_mean = spread.rolling(ma_n, min_periods=ma_n).mean()
    spread_std = spread.rolling(ma_n, min_periods=ma_n).std()

    z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    ret_a = log_a.diff(mov_n).abs()
    ret_b = log_b.diff(mov_n).abs()

    ratio_a_over_b = ret_a / ret_b.replace(0.0, np.nan)
    ratio_b_over_a = ret_b / ret_a.replace(0.0, np.nan)

    single_leg_dislocation = (ratio_a_over_b >= 2.0) | (ratio_b_over_a >= 2.0)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["single_leg_dislocation"] = single_leg_dislocation

    return out


def generate_signals(df_a, df_b, ma_n, entry_z, mov_n, hold_max):
    ind = indicators(df_a, df_b, ma_n, entry_z, mov_n, hold_max)
    z = ind["z"]
    dislocated = ind["single_leg_dislocation"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_valid = z.notna()
    cond_long_raw = z_valid & dislocated & (z <= -entry_z)
    cond_short_raw = z_valid & dislocated & (z >= entry_z)

    z_vals = z.values
    cond_long_vals = cond_long_raw.values
    cond_short_vals = cond_short_raw.values
    z_valid_vals = z_valid.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    ent_long = np.zeros(n, dtype=bool)
    ex_long = np.zeros(n, dtype=bool)
    ent_short = np.zeros(n, dtype=bool)
    ex_short = np.zeros(n, dtype=bool)

    prev_z = np.nan

    for i in range(n):
        current_z = z_vals[i]
        valid = z_valid_vals[i]

        if position != 0:
            bars_in_pos += 1
            crossed_zero = False
            if valid and not math.isnan(prev_z):
                if position == 1 and (prev_z < 0.0 and current_z >= 0.0):
                    crossed_zero = True
                elif position == -1 and (prev_z > 0.0 and current_z <= 0.0):
                    crossed_zero = True

            timed_out = bars_in_pos >= hold_max

            if crossed_zero or timed_out:
                if position == 1:
                    ex_long[i] = True
                else:
                    ex_short[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if cond_long_vals[i]:
                ent_long[i] = True
                position = 1
                bars_in_pos = 0
            elif cond_short_vals[i]:
                ent_short[i] = True
                position = -1
                bars_in_pos = 0

        if valid:
            prev_z = current_z

    entries_long = pd.Series(ent_long, index=idx)
    exits_long = pd.Series(ex_long, index=idx)
    entries_short = pd.Series(ent_short, index=idx)
    exits_short = pd.Series(ex_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short