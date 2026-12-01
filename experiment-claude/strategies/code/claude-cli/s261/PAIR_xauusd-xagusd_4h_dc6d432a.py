import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (20, 200, "int"),
    "z_in": (1.0, 4.0, "float"),
    "z_stop": (2.0, 6.0, "float"),
    "rev_frac": (0.2, 0.9, "float"),
    "hold_max": (2, 30, "int"),
}


def _relative_return_stats(df_a, df_b, vol_n):
    # df_a = xauusd (oro), df_b = xagusd (plata)
    r_g = np.log(df_a["close"]).diff()
    r_s = np.log(df_b["close"]).diff()
    d = r_s - r_g
    sd = d.rolling(vol_n, min_periods=vol_n).std()
    return r_g, r_s, d, sd


def indicators(df_a, df_b, vol_n, z_in, z_stop, rev_frac, hold_max):
    r_g, r_s, d, sd = _relative_return_stats(df_a, df_b, vol_n)
    z = d / sd
    thin_leg_dominant = r_s.abs() > r_g.abs()

    out = pd.DataFrame(index=df_a.index)
    out["r_g"] = r_g
    out["r_s"] = r_s
    out["d"] = d
    out["sd"] = sd
    out["z"] = z
    out["thin_leg_dominant"] = thin_leg_dominant
    return out


def generate_signals(df_a, df_b, vol_n, z_in, z_stop, rev_frac, hold_max):
    r_g, r_s, d, sd = _relative_return_stats(df_a, df_b, vol_n)
    thin_leg_dominant = r_s.abs() > r_g.abs()
    valid = sd.notna() & (sd > 0)

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)   # largo spread: largo xagusd / corto xauusd
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)  # corto spread: largo xauusd / corto xagusd
    exits_short = pd.Series(False, index=idx)

    d_vals = d.values
    sd_vals = sd.values
    valid_vals = valid.values
    thin_vals = thin_leg_dominant.values

    entry_long_raw = valid_vals & (d_vals < -z_in * sd_vals) & thin_vals
    entry_short_raw = valid_vals & (d_vals > z_in * sd_vals) & thin_vals

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0
    entry_d0 = 0.0
    cum_d = 0.0

    for i in range(n):
        if position == 0:
            if entry_long_raw[i]:
                position = 1
                bars_in_pos = 0
                entry_d0 = d_vals[i]
                cum_d = d_vals[i]
                entries_long.iloc[i] = True
            elif entry_short_raw[i]:
                position = -1
                bars_in_pos = 0
                entry_d0 = d_vals[i]
                cum_d = d_vals[i]
                entries_short.iloc[i] = True
        else:
            bars_in_pos += 1
            cum_d += d_vals[i]
            sd_now = sd_vals[i] if valid_vals[i] else np.nan

            do_exit = False

            if position == 1:
                # dislocacion inicial negativa; revierte cuando cum_d sube hacia 0
                if entry_d0 < 0:
                    reverted = cum_d >= (1.0 - rev_frac) * entry_d0
                else:
                    reverted = True
                if reverted:
                    do_exit = True
                if not np.isnan(sd_now) and (cum_d < entry_d0 - z_stop * sd_now):
                    do_exit = True
                if bars_in_pos >= hold_max:
                    do_exit = True
                if do_exit:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if entry_d0 > 0:
                    reverted = cum_d <= (1.0 - rev_frac) * entry_d0
                else:
                    reverted = True
                if reverted:
                    do_exit = True
                if not np.isnan(sd_now) and (cum_d > entry_d0 + z_stop * sd_now):
                    do_exit = True
                if bars_in_pos >= hold_max:
                    do_exit = True
                if do_exit:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short