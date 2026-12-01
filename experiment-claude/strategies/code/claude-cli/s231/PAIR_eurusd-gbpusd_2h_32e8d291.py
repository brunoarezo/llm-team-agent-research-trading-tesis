import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold_bars": (10, 100, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)
    spread_mean = log_spread.rolling(window=lookback, min_periods=lookback).mean()
    spread_std = log_spread.rolling(window=lookback, min_periods=lookback).std()
    zscore = (log_spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold_bars):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold_bars)
    zscore = ind["zscore"]

    n = len(zscore)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 flat, 1 largo del spread, -1 corto del spread
    bars_in_position = 0

    z_values = zscore.to_numpy()

    for i in range(n):
        z = z_values[i]

        if position == 0:
            if not np.isnan(z):
                if z < -z_entry:
                    entries_long[i] = True
                    position = 1
                    bars_in_position = 0
                elif z > z_entry:
                    entries_short[i] = True
                    position = -1
                    bars_in_position = 0
        else:
            bars_in_position += 1
            should_exit = bars_in_position >= max_hold_bars
            if not np.isnan(z) and abs(z) < z_exit:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_position = 0

    entries_long = pd.Series(entries_long, index=df_a.index)
    exits_long = pd.Series(exits_long, index=df_a.index)
    entries_short = pd.Series(entries_short, index=df_a.index)
    exits_short = pd.Series(exits_short, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short