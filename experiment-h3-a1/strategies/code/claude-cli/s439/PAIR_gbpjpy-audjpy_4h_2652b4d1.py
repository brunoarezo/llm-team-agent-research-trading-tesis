import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 220, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 0.8, "float"),
    "max_hold": (6, 90, "int"),
}


def _spread_zscore(df_a, df_b, lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    s = np.log(close_a) - np.log(close_b)
    mean = s.rolling(window=lookback, min_periods=lookback).mean()
    std = s.rolling(window=lookback, min_periods=lookback).std()

    z = (s - mean) / std
    z = z.where(std > 0)

    return idx, s, mean, std, z


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    idx, s, mean, std, z = _spread_zscore(df_a, df_b, lookback)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    out["max_hold"] = max_hold

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    idx, s, mean, std, z = _spread_zscore(df_a, df_b, lookback)

    n = len(idx)
    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    z_vals = z.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valid = not math.isnan(zi) if zi is not None else False
        if isinstance(zi, float):
            valid = not np.isnan(zi)

        if position == 0:
            if valid:
                if zi <= -z_entry:
                    long_entries.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi >= z_entry:
                    short_entries.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_signal = False
            if valid and abs(zi) <= z_exit:
                exit_signal = True
            if bars_in_pos >= max_hold:
                exit_signal = True

            if exit_signal:
                if position == 1:
                    long_exits.iloc[i] = True
                else:
                    short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits