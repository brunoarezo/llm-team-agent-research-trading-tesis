import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "act_window": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "act_ratio": (1.1, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_window, act_window, entry_z, act_ratio, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    mean = spread.rolling(z_window, min_periods=z_window).mean()
    std = spread.rolling(z_window, min_periods=z_window).std()
    z = (spread - mean) / std.replace(0.0, np.nan)

    med_vol_a = vol_a.rolling(act_window, min_periods=act_window).median()
    med_vol_b = vol_b.rolling(act_window, min_periods=act_window).median()

    act_a = vol_a / med_vol_a.replace(0.0, np.nan)
    act_b = vol_b / med_vol_b.replace(0.0, np.nan)

    act_ratio_ba = act_b / act_a.replace(0.0, np.nan)

    stop_z = entry_z + 1.5

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["act_a"] = act_a
    out["act_b"] = act_b
    out["act_ratio_ba"] = act_ratio_ba
    out["entry_z"] = entry_z
    out["exit_z"] = pd.Series(np.nan, index=df_a.index)  # placeholder, exit_z is a param used directly in signals
    out["stop_z"] = stop_z

    return out


def generate_signals(df_a, df_b, z_window, act_window, entry_z, act_ratio, hold_max):
    ind = indicators(df_a, df_b, z_window, act_window, entry_z, act_ratio, hold_max)

    z = ind["z"]
    act_ratio_ba = ind["act_ratio_ba"]
    stop_z = ind["stop_z"]

    exit_z = entry_z * 0.35  # umbral de salida como fracción del umbral de entrada, banda muerta cercana a cero

    valid = z.notna() & act_ratio_ba.notna()

    cheap = valid & (z < -entry_z) & (act_ratio_ba > act_ratio)
    expensive = valid & (z > entry_z) & (act_ratio_ba > act_ratio)

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    stop_vals = stop_z.values

    for i in range(n):
        zi = z_vals[i]
        z_ok = not (zi != zi)  # not NaN

        if position == 0:
            if cheap_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            do_exit = False
            if z_ok:
                if abs(zi) < exit_z:
                    do_exit = True
                elif zi < -stop_vals[i]:
                    do_exit = True
            if bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            do_exit = False
            if z_ok:
                if abs(zi) < exit_z:
                    do_exit = True
                elif zi > stop_vals[i]:
                    do_exit = True
            if bars_in_pos >= hold_max:
                do_exit = True
            if do_exit:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short