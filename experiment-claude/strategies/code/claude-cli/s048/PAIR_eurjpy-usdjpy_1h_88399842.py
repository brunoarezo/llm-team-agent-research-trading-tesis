import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
    "vol_pct_win": (100, 800, "int"),
}


def _spread_and_stats(df_a, df_b, z_win, vol_pct_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(window=z_win, min_periods=z_win).mean().shift(1)
    std = spread.rolling(window=z_win, min_periods=z_win).std().shift(1)

    z = (spread - mean) / std

    vol_rank = std.rolling(window=vol_pct_win, min_periods=vol_pct_win).apply(
        lambda x: (x[-1] > x[:-1]).mean() if len(x) > 1 else np.nan,
        raw=True,
    )

    return spread, mean, std, z, vol_rank


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_pct_win):
    spread, mean, std, z, vol_rank = _spread_and_stats(df_a, df_b, z_win, vol_pct_win)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max, vol_pct_win):
    spread, mean, std, z, vol_rank = _spread_and_stats(df_a, df_b, z_win, vol_pct_win)

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    vol_ok = vol_rank >= 0.20

    z_vals = z.values
    vol_ok_vals = vol_ok.values
    valid = ~np.isnan(z_vals) & vol_ok_vals

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        ok = valid[i]

        if position == 0:
            if ok and zi < -z_entry:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif ok and zi > z_entry:
                es[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (not np.isnan(zi) and abs(zi) < z_exit) or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (not np.isnan(zi) and abs(zi) < z_exit) or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short