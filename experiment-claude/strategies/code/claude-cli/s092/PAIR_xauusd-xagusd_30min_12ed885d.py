import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "vol_min": (0.5, 2.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, vol_min, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_spread = np.log(close_a) - np.log(close_b)

    spread_mean = log_spread.rolling(window=z_win, min_periods=z_win).mean()
    spread_std = log_spread.rolling(window=z_win, min_periods=z_win).std()
    zscore = (log_spread - spread_mean) / spread_std

    vol_window = z_win * 5
    vol_median = spread_std.rolling(window=vol_window, min_periods=vol_window).median()
    vol_ratio = spread_std / vol_median

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "vol_ratio": vol_ratio,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entry, vol_min, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, vol_min, hold_max)
    idx = ind.index
    n = len(idx)

    z_arr = ind["zscore"].to_numpy(copy=True)
    vol_arr = ind["vol_ratio"].to_numpy(copy=True)

    entries_long = [False] * n
    exits_long = [False] * n
    entries_short = [False] * n
    exits_short = [False] * n

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        zi = z_arr[i]
        vi = vol_arr[i]

        if not np.isfinite(zi) or not np.isfinite(vi):
            continue

        if position == 0:
            if zi < -z_entry and vi > vol_min:
                entries_long[i] = True
                position = 1
                bars_in_position = 0
            elif zi > z_entry and vi > vol_min:
                entries_short[i] = True
                position = -1
                bars_in_position = 0
        elif position == 1:
            bars_in_position += 1
            if abs(zi) < 0.25 or bars_in_position >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if abs(zi) < 0.25 or bars_in_position >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_position = 0

    entries_long = pd.Series(entries_long, index=idx, dtype=bool)
    exits_long = pd.Series(exits_long, index=idx, dtype=bool)
    entries_short = pd.Series(entries_short, index=idx, dtype=bool)
    exits_short = pd.Series(exits_short, index=idx, dtype=bool)

    return entries_long, exits_long, entries_short, exits_short