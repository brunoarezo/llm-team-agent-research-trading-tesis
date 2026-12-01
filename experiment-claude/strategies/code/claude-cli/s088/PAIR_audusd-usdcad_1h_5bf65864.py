import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "median_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "max_hold": (5, 100, "int"),
    "vol_cap": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, median_window, z_entry, z_exit, max_hold, vol_cap):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) + np.log(close_b)

    median = spread.rolling(median_window).median()
    abs_dev = (spread - median).abs()
    mad = abs_dev.rolling(median_window).median()

    scaled_mad = 1.4826 * mad
    z = (spread - median) / scaled_mad.replace(0.0, np.nan)

    mad_median_500 = mad.rolling(500, min_periods=median_window).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["median"] = median
    out["mad"] = mad
    out["z"] = z
    out["mad_median_500"] = mad_median_500
    out["vol_ok"] = mad <= (vol_cap * mad_median_500)

    return out


def generate_signals(df_a, df_b, median_window, z_entry, z_exit, max_hold, vol_cap):
    ind = indicators(df_a, df_b, median_window, z_entry, z_exit, max_hold, vol_cap)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.values
    vol_vals = vol_ok.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valid = not (math.isnan(zi) if zi is not None else True)
        vi = bool(vol_vals[i]) if valid else False

        if position == 0:
            if valid and vi:
                if zi < -z_entry:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_entry:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            do_exit = False
            if valid and abs(zi) < z_exit:
                do_exit = True
            elif bars_in_pos >= max_hold:
                do_exit = True
            if do_exit:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            do_exit = False
            if valid and abs(zi) < z_exit:
                do_exit = True
            elif bars_in_pos >= max_hold:
                do_exit = True
            if do_exit:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short