import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_short": (2, 20, "int"),
    "n_vol": (20, 120, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "hold_max": (10, 80, "int"),
    "vol_floor_pct": (5.0, 40.0, "float"),
}


def indicators(df_a, df_b, n_short, n_vol, entry_z, hold_max, vol_floor_pct):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    d = r - r.shift(n_short)
    d_std = d.rolling(window=n_vol, min_periods=n_vol).std()
    d_z = d / d_std.replace(0.0, np.nan)

    vol_floor = d_std.rolling(window=n_vol, min_periods=n_vol).quantile(vol_floor_pct / 100.0)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["d"] = d
    out["d_std"] = d_std
    out["d_z"] = d_z
    out["vol_floor"] = vol_floor
    return out


def generate_signals(df_a, df_b, n_short, n_vol, entry_z, hold_max, vol_floor_pct):
    ind = indicators(df_a, df_b, n_short, n_vol, entry_z, hold_max, vol_floor_pct)
    d_z = ind["d_z"]
    d_std = ind["d_std"]
    vol_floor = ind["vol_floor"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = d_z.notna() & d_std.notna() & vol_floor.notna() & (d_std > vol_floor)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    d_z_vals = d_z.values
    valid_vals = valid.values

    for i in range(n):
        z = d_z_vals[i]
        ok = valid_vals[i]

        if position == 0:
            if ok and z < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif ok and z > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            timed_out = bars_in_pos >= hold_max

            if position == 1:
                crossed = ok and z > 0
                if crossed or timed_out:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                crossed = ok and z < 0
                if crossed or timed_out:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short