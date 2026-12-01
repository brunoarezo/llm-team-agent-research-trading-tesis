import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "window": (20, 260, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold_bars": (6, 80, "int"),
}


def _spread_and_zscore(df_a, df_b, window):
    common_index = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_index, "close"]
    close_b = df_b.loc[common_index, "close"]

    spread = np.log(close_a) - np.log(close_b)

    roll_mean = spread.rolling(window=window, min_periods=window).mean()
    roll_std = spread.rolling(window=window, min_periods=window).std()

    zscore = (spread - roll_mean) / roll_std

    roll_std_median = roll_std.rolling(window=500, min_periods=1).median()

    return spread, roll_mean, roll_std, zscore, roll_std_median


def indicators(df_a, df_b, window, z_entry, z_exit, max_hold_bars):
    spread, roll_mean, roll_std, zscore, roll_std_median = _spread_and_zscore(
        df_a, df_b, window
    )

    vol_ratio = roll_std / roll_std_median

    out = pd.DataFrame(
        {
            "spread": spread,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "zscore": zscore,
            "roll_std_median": roll_std_median,
            "vol_ratio": vol_ratio,
        }
    )
    return out


def generate_signals(df_a, df_b, window, z_entry, z_exit, max_hold_bars):
    spread, roll_mean, roll_std, zscore, roll_std_median = _spread_and_zscore(
        df_a, df_b, window
    )

    idx = spread.index
    n = len(idx)

    vol_ratio = roll_std / roll_std_median
    regime_ok = vol_ratio <= 2.0

    valid = zscore.notna() & roll_std_median.notna() & regime_ok

    z = zscore.to_numpy()
    valid_arr = valid.to_numpy()

    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    # state: 0 = flat, 1 = long spread, -1 = short spread
    state = 0
    bars_in_trade = 0

    for i in range(n):
        if not valid_arr[i]:
            # cannot evaluate: if already in a position, let it continue
            # (no new entries/exits triggered on invalid bars besides
            # bookkeeping of hold time, since we have no z to judge exit)
            if state != 0:
                bars_in_trade += 1
            continue

        zi = z[i]

        if state == 0:
            if zi < -z_entry:
                long_entries[i] = True
                state = 1
                bars_in_trade = 0
            elif zi > z_entry:
                short_entries[i] = True
                state = -1
                bars_in_trade = 0
        elif state == 1:
            bars_in_trade += 1
            if abs(zi) < z_exit or bars_in_trade >= max_hold_bars:
                long_exits[i] = True
                state = 0
                bars_in_trade = 0
        elif state == -1:
            bars_in_trade += 1
            if abs(zi) < z_exit or bars_in_trade >= max_hold_bars:
                short_exits[i] = True
                state = 0
                bars_in_trade = 0

    long_entries = pd.Series(long_entries, index=idx)
    long_exits = pd.Series(long_exits, index=idx)
    short_entries = pd.Series(short_entries, index=idx)
    short_exits = pd.Series(short_exits, index=idx)

    return long_entries, long_exits, short_entries, short_exits