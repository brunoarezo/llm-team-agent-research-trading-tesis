import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 250, "int"),
    "z_entry": (1.5, 2.5, "float"),
    "z_exit": (0.0, 0.5, "float"),
    "vol_pct": (0.8, 1.0, "float"),
    "max_hold": (20, 60, "int"),
}


def _compute(df_a, df_b, lookback, vol_pct):
    close_a = df_a["close"]
    close_b = df_b["close"]
    r = np.log(close_a) - np.log(close_b)

    mean_r = r.rolling(lookback, min_periods=lookback).mean()
    std_r = r.rolling(lookback, min_periods=lookback).std()

    z = (r - mean_r) / std_r

    vol_rank = std_r.rolling(lookback, min_periods=lookback).rank(pct=True)
    vol_ok = vol_rank <= vol_pct

    return r, mean_r, std_r, z, vol_rank, vol_ok


def indicators(df_a, df_b, lookback, z_entry, z_exit, vol_pct, max_hold):
    r, mean_r, std_r, z, vol_rank, vol_ok = _compute(df_a, df_b, lookback, vol_pct)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["mean_r"] = mean_r
    out["std_r"] = std_r
    out["z"] = z
    out["vol_rank"] = vol_rank
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, vol_pct, max_hold):
    r, mean_r, std_r, z, vol_rank, vol_ok = _compute(df_a, df_b, lookback, vol_pct)

    n = len(df_a)
    long_entries = pd.Series(False, index=df_a.index)
    long_exits = pd.Series(False, index=df_a.index)
    short_entries = pd.Series(False, index=df_a.index)
    short_exits = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    state = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    long_e = np.zeros(n, dtype=bool)
    long_x = np.zeros(n, dtype=bool)
    short_e = np.zeros(n, dtype=bool)
    short_x = np.zeros(n, dtype=bool)

    for i in range(n):
        zv = z_vals[i]
        vok = vol_ok_vals[i]

        valid = not (np.isnan(zv))

        if state == 0:
            if valid and vok:
                if zv <= -z_entry:
                    state = 1
                    bars_in_pos = 0
                    long_e[i] = True
                elif zv >= z_entry:
                    state = -1
                    bars_in_pos = 0
                    short_e[i] = True
        elif state == 1:
            bars_in_pos += 1
            exit_rev = valid and (abs(zv) <= z_exit)
            exit_time = bars_in_pos >= max_hold
            if exit_rev or exit_time:
                long_x[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            exit_rev = valid and (abs(zv) <= z_exit)
            exit_time = bars_in_pos >= max_hold
            if exit_rev or exit_time:
                short_x[i] = True
                state = 0
                bars_in_pos = 0

    long_entries = pd.Series(long_e, index=df_a.index)
    long_exits = pd.Series(long_x, index=df_a.index)
    short_entries = pd.Series(short_e, index=df_a.index)
    short_exits = pd.Series(short_x, index=df_a.index)

    return long_entries, long_exits, short_entries, short_exits