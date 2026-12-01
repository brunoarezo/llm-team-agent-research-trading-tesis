import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_n": (10, 120, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
    "vol_win": (50, 400, "int"),
}


def indicators(df_a, df_b, lookback_n, entry_z, exit_z, hold_max, vol_win):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ret_a = np.log(close_a).diff()
    ret_b = np.log(close_b).diff()

    roll_a = ret_a.rolling(lookback_n).sum()
    roll_b = ret_b.rolling(lookback_n).sum()

    std_a = ret_a.rolling(lookback_n).std()
    std_b = ret_b.rolling(lookback_n).std()

    scale = math.sqrt(lookback_n)
    norm_a = roll_a / (std_a * scale)
    norm_b = roll_b / (std_b * scale)

    spread = norm_a - norm_b
    spread_mean = spread.rolling(lookback_n).mean()
    spread_std = spread.rolling(lookback_n).std()
    zscore = (spread - spread_mean) / spread_std

    vol_realized = (std_a + std_b) / 2.0
    vol_threshold = vol_realized.rolling(vol_win).quantile(0.9)
    vol_ok = vol_realized <= vol_threshold

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "norm_a": norm_a,
            "norm_b": norm_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "vol_realized": vol_realized,
            "vol_threshold": vol_threshold,
            "vol_ok": vol_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback_n, entry_z, exit_z, hold_max, vol_win):
    ind = indicators(df_a, df_b, lookback_n, entry_z, exit_z, hold_max, vol_win)
    idx = ind.index

    z_vals = ind["zscore"].values
    vol_ok_vals = ind["vol_ok"].fillna(False).values

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 flat, 1 largo del spread, -1 corto del spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_ok_vals[i]
        valid = not np.isnan(zi)

        if position == 0:
            if valid and vi and zi < -entry_z:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif valid and vi and zi > entry_z:
                entries_short[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            if position == 1:
                if (valid and abs(zi) < exit_z) or bars_held >= hold_max:
                    exits_long[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                if (valid and abs(zi) < exit_z) or bars_held >= hold_max:
                    exits_short[i] = True
                    position = 0
                    bars_held = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short