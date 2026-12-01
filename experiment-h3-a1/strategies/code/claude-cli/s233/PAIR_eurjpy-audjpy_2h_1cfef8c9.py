import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_len": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "vol_cap": (1.2, 4.0, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, z_len, z_entry, vol_cap, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    mean = log_ratio.rolling(z_len, min_periods=z_len).mean()
    std = log_ratio.rolling(z_len, min_periods=z_len).std()
    z = (log_ratio - mean) / std.replace(0.0, np.nan)

    vol_median = std.rolling(250, min_periods=250).median()
    vol_ratio = std / vol_median.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, z_len, z_entry, vol_cap, hold_max):
    ind = indicators(df_a, df_b, z_len, z_entry, vol_cap, hold_max)
    z = ind["zscore"]
    vol_ratio = ind["vol_ratio"]

    n = len(df_a)
    index = df_a.index

    entries_long = pd.Series(False, index=index)
    exits_long = pd.Series(False, index=index)
    entries_short = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    z_vals = z.to_numpy()
    vol_vals = vol_ratio.to_numpy()

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        voli = vol_vals[i]
        valid = not (np.isnan(zi) or np.isnan(voli))

        if position == 0:
            if valid and voli <= vol_cap:
                if zi <= -z_entry:
                    entries_long_arr[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi >= z_entry:
                    entries_short_arr[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            reverted = valid and (
                (position == 1 and zi >= 0.0) or (position == -1 and zi <= 0.0)
            )
            timed_out = bars_in_pos >= hold_max

            if reverted or timed_out:
                if position == 1:
                    exits_long_arr[i] = True
                else:
                    exits_short_arr[i] = True
                position = 0
                bars_in_pos = 0

    entries_long[:] = entries_long_arr
    exits_long[:] = exits_long_arr
    entries_short[:] = entries_short_arr
    exits_short[:] = exits_short_arr

    return entries_long, exits_long, entries_short, exits_short