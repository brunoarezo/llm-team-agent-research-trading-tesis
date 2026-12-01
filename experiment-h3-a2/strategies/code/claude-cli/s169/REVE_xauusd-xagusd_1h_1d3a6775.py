import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (100, 600, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "hold_max": (24, 300, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max):
    common_idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    roll_mean = log_ratio.rolling(lookback).mean()
    roll_std = log_ratio.rolling(lookback).std()

    z_raw = (log_ratio - roll_mean) / roll_std
    # Desplazado una barra: la decisión en t usa solo información
    # confirmada hasta t-1, nunca la barra en curso.
    z_signal = z_raw.shift(1)

    vol_median = roll_std.rolling(lookback * 4).median()
    vol_std_signal = roll_std.shift(1)
    vol_median_signal = vol_median.shift(1)
    regime_ok = vol_std_signal > vol_median_signal

    out = pd.DataFrame(index=common_idx)
    out["log_ratio"] = log_ratio
    out["roll_mean"] = roll_mean
    out["roll_std"] = roll_std
    out["z_raw"] = z_raw
    out["z_signal"] = z_signal
    out["vol_median"] = vol_median
    out["regime_ok"] = regime_ok.fillna(False)

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max)
    idx = ind.index

    z_signal = ind["z_signal"]
    regime_ok = ind["regime_ok"]
    prev_z = z_signal.shift(1)

    cross_down = (prev_z > -z_entry) & (z_signal <= -z_entry)
    cross_up = (prev_z < z_entry) & (z_signal >= z_entry)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_i = None

    z_vals = z_signal.values
    regime_vals = regime_ok.values
    cross_down_vals = cross_down.values
    cross_up_vals = cross_up.values

    for i in range(len(idx)):
        z_now = z_vals[i]

        if position == 0:
            if not regime_vals[i]:
                continue
            if bool(cross_down_vals[i]):
                entries_long.iloc[i] = True
                position = 1
                entry_i = i
            elif bool(cross_up_vals[i]):
                entries_short.iloc[i] = True
                position = -1
                entry_i = i

        elif position == 1:
            if pd.isna(z_now):
                continue
            bars_held = i - entry_i
            if (abs(z_now) <= z_exit) or (bars_held >= hold_max) or (z_now <= -z_stop):
                exits_long.iloc[i] = True
                position = 0
                entry_i = None

        elif position == -1:
            if pd.isna(z_now):
                continue
            bars_held = i - entry_i
            if (abs(z_now) <= z_exit) or (bars_held >= hold_max) or (z_now >= z_stop):
                exits_short.iloc[i] = True
                position = 0
                entry_i = None

    entries_long = entries_long.reindex(df_a.index, fill_value=False)
    exits_long = exits_long.reindex(df_a.index, fill_value=False)
    entries_short = entries_short.reindex(df_a.index, fill_value=False)
    exits_short = exits_short.reindex(df_a.index, fill_value=False)

    return entries_long, exits_long, entries_short, exits_short