import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "min_amplitude": (0.0005, 0.02, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, min_amplitude, hold_max):
    cad_leg = -np.log(df_a["close"])
    nzd_leg = np.log(df_b["close"])

    cad_ma = cad_leg.rolling(lookback).mean()
    nzd_ma = nzd_leg.rolling(lookback).mean()

    cad_norm = cad_leg - cad_ma
    nzd_norm = nzd_leg - nzd_ma

    spread = cad_norm - nzd_norm
    spread_std = spread.rolling(lookback).std()

    z = spread / spread_std
    amplitude = spread.abs()

    out = pd.DataFrame(index=df_a.index)
    out["cad_leg"] = cad_leg
    out["nzd_leg"] = nzd_leg
    out["cad_norm"] = cad_norm
    out["nzd_norm"] = nzd_norm
    out["spread"] = spread
    out["spread_std"] = spread_std
    out["z"] = z
    out["amplitude"] = amplitude
    out["min_amplitude"] = min_amplitude
    out["entry_z"] = entry_z
    out["exit_z"] = exit_z

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, min_amplitude, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, min_amplitude, hold_max)
    z = ind["z"]
    amplitude = ind["amplitude"]

    valid = z.notna() & amplitude.notna()
    amp_ok = amplitude > min_amplitude

    raw_long_entry = (z < -entry_z) & amp_ok & valid
    raw_short_entry = (z > entry_z) & amp_ok & valid
    exit_cond = (z.abs() < exit_z) & valid

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values
    exit_vals = exit_cond.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 0:
            if raw_long_vals[i] and not raw_short_vals[i]:
                entries_long.iat[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i] and not raw_long_vals[i]:
                entries_short.iat[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                exits_long.iat[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                exits_short.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short