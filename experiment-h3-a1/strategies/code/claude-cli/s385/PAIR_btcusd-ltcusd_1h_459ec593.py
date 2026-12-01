import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.5, 3.5, "float"),
    "z_exit": (0.2, 1.2, "float"),
    "max_hold": (10, 150, "int"),
}


def _compute_core(df_a, df_b, lookback):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    spread = spread.rename("spread")

    mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std(ddof=0)

    long_window = lookback * 4
    std_median = std.rolling(window=long_window, min_periods=long_window).median()

    z = (spread - mean) / std.replace(0.0, np.nan)

    return idx, spread, mean, std, std_median, z


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    idx, spread, mean, std, std_median, z = _compute_core(df_a, df_b, lookback)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["spread_std_median"] = std_median
    out["zscore"] = z
    out["vol_filter_ok"] = (std > std_median).astype(float)

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    idx, spread, mean, std, std_median, z = _compute_core(df_a, df_b, lookback)

    n = len(idx)
    z_vals = z.to_numpy(copy=True)
    vol_ok_vals = (std > std_median).to_numpy(copy=True)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    for i in range(n):
        zv = z_vals[i]
        vol_ok = bool(vol_ok_vals[i]) if not pd.isna(vol_ok_vals[i]) else False
        valid = not pd.isna(zv)

        if position == 0:
            if valid and vol_ok:
                if zv < -z_entry:
                    entries_long[i] = True
                    position = 1
                    bars_in_trade = 0
                elif zv > z_entry:
                    entries_short[i] = True
                    position = -1
                    bars_in_trade = 0
        else:
            bars_in_trade += 1
            should_exit = False
            if valid and abs(zv) < z_exit:
                should_exit = True
            elif bars_in_trade >= max_hold:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_trade = 0

    entries_long = pd.Series(entries_long, index=idx, name="entries_long")
    exits_long = pd.Series(exits_long, index=idx, name="exits_long")
    entries_short = pd.Series(entries_short, index=idx, name="entries_short")
    exits_short = pd.Series(exits_short, index=idx, name="exits_short")

    return entries_long, exits_long, entries_short, exits_short