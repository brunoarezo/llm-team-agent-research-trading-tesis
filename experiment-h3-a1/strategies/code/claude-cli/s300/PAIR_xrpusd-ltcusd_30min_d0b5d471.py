import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_win": (20, 200, "int"),
    "hold_max": (10, 200, "int"),
}


def _build_frame(df_a, df_b, z_win, vol_win):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"].astype(float)
    close_b = df_b.loc[common_idx, "close"].astype(float)

    log_ratio = np.log(close_a) - np.log(close_b)
    mean = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(window=z_win, min_periods=z_win).std()
    z = (log_ratio - mean) / std

    vol_median = std.rolling(window=vol_win, min_periods=vol_win).median()
    vol_ok = std > vol_median

    out = pd.DataFrame(index=common_idx)
    out["log_ratio"] = log_ratio
    out["ratio_mean"] = mean
    out["ratio_std"] = std
    out["z"] = z
    out["vol_median"] = vol_median
    out["vol_ok"] = vol_ok
    return out


def indicators(df_a, df_b, z_win, z_entry, z_exit, vol_win, hold_max):
    return _build_frame(df_a, df_b, z_win, vol_win)


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, vol_win, hold_max):
    frame = _build_frame(df_a, df_b, z_win, vol_win)
    idx = frame.index
    n = len(idx)

    z = frame["z"].to_numpy(copy=True)
    vol_ok = frame["vol_ok"].to_numpy(copy=True)
    valid = ~np.isnan(z) & ~np.isnan(frame["vol_median"].to_numpy(copy=True))

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        ok = bool(vol_ok[i]) if valid[i] else False
        z_valid = valid[i]

        if position == 0:
            if z_valid and ok and zi < -z_entry:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif z_valid and ok and zi > z_entry:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            converged = z_valid and abs(zi) < z_exit
            timed_out = bars_in_pos >= hold_max
            if converged or timed_out:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            converged = z_valid and abs(zi) < z_exit
            timed_out = bars_in_pos >= hold_max
            if converged or timed_out:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx, name="entries_long")
    exits_long = pd.Series(exits_long, index=idx, name="exits_long")
    entries_short = pd.Series(entries_short, index=idx, name="entries_short")
    exits_short = pd.Series(exits_short, index=idx, name="exits_short")

    return entries_long, exits_long, entries_short, exits_short