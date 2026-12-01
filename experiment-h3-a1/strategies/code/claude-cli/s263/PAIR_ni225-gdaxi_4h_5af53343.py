import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_z(df_a, df_b, z_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std()

    z = (spread - mean) / std.replace(0, np.nan)

    traded_a = df_a["volume"] > 0
    traded_b = df_b["volume"] > 0
    both_traded = (traded_a & traded_b).reindex(spread.index, fill_value=False)

    return spread, mean, std, z, both_traded


def indicators(df_a, df_b, z_n, z_in, z_out, hold_max):
    spread, mean, std, z, both_traded = _spread_z(df_a, df_b, z_n)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["both_traded"] = both_traded
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, hold_max):
    spread, mean, std, z, both_traded = _spread_z(df_a, df_b, z_n)

    valid = z.notna() & both_traded

    cheap = valid & (z < -z_in)
    expensive = valid & (z > z_in)
    inside_band = valid & (z.abs() < z_out)

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    cheap_arr = cheap.to_numpy()
    expensive_arr = expensive.to_numpy()
    inside_arr = inside_band.to_numpy()
    valid_arr = valid.to_numpy()

    for i in range(n):
        if position == 0:
            if valid_arr[i] and cheap_arr[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif valid_arr[i] and expensive_arr[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            time_stop = bars_in_pos >= hold_max
            if position == 1:
                if (valid_arr[i] and inside_arr[i]) or time_stop:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if (valid_arr[i] and inside_arr[i]) or time_stop:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short