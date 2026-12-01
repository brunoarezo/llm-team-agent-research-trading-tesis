import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (5, 100, "int"),
    "sigma_min_pct": (0.05, 0.5, "float"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, sigma_min_pct):
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(df_a.index)

    spread = np.log(close_a) - np.log(close_b)

    spread_mean = spread.rolling(z_window, min_periods=z_window).mean().shift(1)
    spread_std = spread.rolling(z_window, min_periods=z_window).std(ddof=1).shift(1)

    zscore = (spread - spread_mean) / spread_std

    sigma_threshold = spread_std.rolling(500, min_periods=100).quantile(sigma_min_pct)
    sigma_ok = spread_std > sigma_threshold

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "sigma_threshold": sigma_threshold,
            "sigma_ok": sigma_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max, sigma_min_pct):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, sigma_min_pct)

    z = ind["zscore"].values
    sigma_ok = ind["sigma_ok"].values
    n = len(ind)

    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    position = 0
    entry_idx = -1

    for i in range(n):
        zi = z[i]
        valid = not np.isnan(zi) and bool(sigma_ok[i]) if not np.isnan(zi) else False

        if position == 0:
            if valid:
                if zi < -z_entry:
                    long_entries[i] = True
                    position = 1
                    entry_idx = i
                elif zi > z_entry:
                    short_entries[i] = True
                    position = -1
                    entry_idx = i
        elif position == 1:
            bars_held = i - entry_idx
            if np.isnan(zi):
                if bars_held >= hold_max:
                    long_exits[i] = True
                    position = 0
            elif abs(zi) < z_exit or bars_held >= hold_max:
                long_exits[i] = True
                position = 0
        elif position == -1:
            bars_held = i - entry_idx
            if np.isnan(zi):
                if bars_held >= hold_max:
                    short_exits[i] = True
                    position = 0
            elif abs(zi) < z_exit or bars_held >= hold_max:
                short_exits[i] = True
                position = 0

    idx = ind.index
    return (
        pd.Series(long_entries, index=idx),
        pd.Series(long_exits, index=idx),
        pd.Series(short_entries, index=idx),
        pd.Series(short_exits, index=idx),
    )