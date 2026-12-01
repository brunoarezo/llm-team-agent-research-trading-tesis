import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_bars": (10, 80, "int"),
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _ret_spread_z(df_a, df_b, lookback_bars, z_window):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a - log_a.shift(lookback_bars)
    ret_b = log_b - log_b.shift(lookback_bars)

    spread = ret_a - ret_b

    mean = spread.rolling(window=z_window, min_periods=z_window).mean()
    std = spread.rolling(window=z_window, min_periods=z_window).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    return spread, mean, std, z


def indicators(df_a, df_b, lookback_bars, z_window, z_entry, z_exit, hold_max):
    spread, mean, std, z = _ret_spread_z(df_a, df_b, lookback_bars, z_window)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = np.log(df_a["close"]) - np.log(df_a["close"]).shift(lookback_bars)
    out["ret_b"] = np.log(df_b["close"]) - np.log(df_b["close"]).shift(lookback_bars)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit

    return out


def generate_signals(df_a, df_b, lookback_bars, z_window, z_entry, z_exit, hold_max):
    _, _, _, z = _ret_spread_z(df_a, df_b, lookback_bars, z_window)

    n = len(z)
    idx = z.index

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            bars_in_position = bars_in_position + 1 if position != 0 else 0
            continue

        if position == 0:
            if zi < -z_entry:
                long_entries.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zi > z_entry:
                short_entries.iloc[i] = True
                position = -1
                bars_in_position = 0
        else:
            bars_in_position += 1
            exit_by_reversion = abs(zi) < z_exit
            exit_by_time = bars_in_position >= hold_max

            if position == 1 and (exit_by_reversion or exit_by_time):
                long_exits.iloc[i] = True
                position = 0
                bars_in_position = 0
            elif position == -1 and (exit_by_reversion or exit_by_time):
                short_exits.iloc[i] = True
                position = 0
                bars_in_position = 0

    return long_entries, long_exits, short_entries, short_exits