import numpy as np
import pandas as pd

PARAM_SPACE = {
    "chg_bars": (3, 24, "int"),
    "vol_window": (20, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_frac": (0.1, 0.6, "float"),
    "hold_max": (10, 150, "int"),
}


def _leg_vol(df, chg_bars):
    ret = np.log(df["close"]).diff()
    return ret.rolling(chg_bars).std()


def indicators(df_a, df_b, chg_bars, vol_window, entry_z, exit_frac, hold_max):
    spread_d = np.log(df_a["close"]) - np.log(df_b["close"])
    delta = spread_d - spread_d.shift(chg_bars)
    sigma = delta.rolling(vol_window).std()
    zscore = delta / sigma

    vol_a = _leg_vol(df_a, chg_bars)
    vol_b = _leg_vol(df_b, chg_bars)
    joint_vol = (vol_a + vol_b) / 2.0
    vol_rank = joint_vol.rolling(vol_window).rank(pct=True)

    out = pd.DataFrame(index=df_a.index)
    out["spread_d"] = spread_d
    out["delta"] = delta
    out["sigma"] = sigma
    out["zscore"] = zscore
    out["joint_vol"] = joint_vol
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, chg_bars, vol_window, entry_z, exit_frac, hold_max):
    ind = indicators(df_a, df_b, chg_bars, vol_window, entry_z, exit_frac, hold_max)
    zscore = ind["zscore"]
    vol_rank = ind["vol_rank"]

    n = len(df_a)
    idx = df_a.index

    calm_regime = vol_rank < 0.9

    raw_long_entry = (zscore < -entry_z) & calm_regime
    raw_short_entry = (zscore > entry_z) & calm_regime

    valid = zscore.notna() & vol_rank.notna()
    raw_long_entry = raw_long_entry & valid
    raw_short_entry = raw_short_entry & valid

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    exit_level = exit_frac * entry_z
    stop_level = 2.0 * entry_z

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = zscore.values
    long_raw_vals = raw_long_entry.values
    short_raw_vals = raw_short_entry.values

    for i in range(n):
        z = z_vals[i]

        if position == 0:
            if not np.isnan(z):
                if long_raw_vals[i]:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif short_raw_vals[i]:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            do_exit = False

            if np.isnan(z):
                do_exit = False
            else:
                if position == 1:
                    if z >= -exit_level:
                        do_exit = True
                    elif z < -stop_level:
                        do_exit = True
                elif position == -1:
                    if z <= exit_level:
                        do_exit = True
                    elif z > stop_level:
                        do_exit = True

            if bars_in_pos >= hold_max:
                do_exit = True

            if do_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short