import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "std_n": (20, 120, "int"),
    "z": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, std_n, z, hold_max):
    lookback = int(lookback)
    std_n = int(std_n)
    hold_max = int(hold_max)

    log_ret_a = np.log(df_a["close"]).diff()
    log_ret_b = np.log(df_b["close"]).diff()

    cum_ret_a = log_ret_a.rolling(lookback).sum()
    cum_ret_b = log_ret_b.rolling(lookback).sum()

    spread = cum_ret_a - cum_ret_b
    spread_std = spread.rolling(std_n).std()

    z_score = spread / spread_std

    out = pd.DataFrame(index=df_a.index)
    out["cum_ret_a"] = cum_ret_a
    out["cum_ret_b"] = cum_ret_b
    out["spread"] = spread
    out["spread_std"] = spread_std
    out["z_score"] = z_score
    return out


def generate_signals(df_a, df_b, lookback, std_n, z, hold_max):
    ind = indicators(df_a, df_b, lookback, std_n, z, hold_max)
    zscore = ind["z_score"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    zvals = zscore.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zc = zvals[i]

        if position == 0:
            if not math.isnan(zc):
                if zc < -z:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zc > z:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            prev_z = zvals[i - 1] if i > 0 else np.nan

            crossed_zero = False
            if not math.isnan(zc) and not math.isnan(prev_z):
                if position == 1 and (prev_z < 0 and zc >= 0):
                    crossed_zero = True
                elif position == -1 and (prev_z > 0 and zc <= 0):
                    crossed_zero = True

            timed_out = bars_in_pos >= hold_max

            if crossed_zero or timed_out:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short