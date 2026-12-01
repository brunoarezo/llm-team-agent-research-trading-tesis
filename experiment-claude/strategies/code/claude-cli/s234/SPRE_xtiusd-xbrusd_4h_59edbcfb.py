import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
    "vol_win_mult": (2, 8, "int"),
}


def _spread_stats(df_a, df_b, z_win, vol_win_mult):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    mean = s.rolling(z_win, min_periods=z_win).mean()
    std = s.rolling(z_win, min_periods=z_win).std()
    z = (s - mean) / std

    vol_win = int(z_win * vol_win_mult)
    med_std = std.rolling(vol_win, min_periods=vol_win).median()

    return s, mean, std, z, med_std


def indicators(df_a, df_b, z_win, z_in, z_out, hold_max, vol_win_mult):
    s, mean, std, z, med_std = _spread_stats(df_a, df_b, z_win, vol_win_mult)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["std_median"] = med_std
    out["size_ok"] = std > med_std
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, hold_max, vol_win_mult):
    s, mean, std, z, med_std = _spread_stats(df_a, df_b, z_win, vol_win_mult)

    n = len(df_a)
    idx = df_a.index

    size_ok = (std > med_std).fillna(False)
    valid = z.notna() & med_std.notna()

    cheap = (z <= -z_in) & size_ok & valid   # spread barato -> largo
    expensive = (z >= z_in) & size_ok & valid  # spread caro -> corto
    close_z = (z.abs() <= z_out) & z.notna()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    cheap_arr = cheap.to_numpy()
    expensive_arr = expensive.to_numpy()
    close_arr = close_z.to_numpy()

    for i in range(n):
        if position == 0:
            if cheap_arr[i]:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_arr[i]:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            do_exit = close_arr[i] or bars_in_pos >= hold_max
            if do_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short