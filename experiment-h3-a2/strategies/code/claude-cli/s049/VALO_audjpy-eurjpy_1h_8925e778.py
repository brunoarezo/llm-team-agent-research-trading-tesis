import numpy as np
import pandas as pd

PARAM_SPACE = {
    "move_n": (2, 12, "int"),
    "vol_win": (10, 80, "int"),
    "k_entry": (1.0, 3.0, "float"),
    "london_start": (6, 10, "int"),
    "win_hours": (1, 4, "int"),
    "hold_max": (2, 12, "int"),
}


def indicators(df_a, df_b, move_n, vol_win, k_entry, london_start, win_hours, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a - log_a.shift(move_n)
    ret_b = log_b - log_b.shift(move_n)

    d = ret_a - ret_b
    d_std = d.rolling(vol_win).std()
    zd = d / d_std

    hour = pd.Series(df_a.index.hour, index=df_a.index)
    start = london_start % 24
    end = (london_start + win_hours) % 24
    if start < end:
        in_window = (hour >= start) & (hour < end)
    else:
        in_window = (hour >= start) | (hour < end)

    out = pd.DataFrame(index=df_a.index)
    out["d"] = d
    out["d_std"] = d_std
    out["zd"] = zd
    out["in_window"] = in_window
    return out


def generate_signals(df_a, df_b, move_n, vol_win, k_entry, london_start, win_hours, hold_max):
    ind = indicators(df_a, df_b, move_n, vol_win, k_entry, london_start, win_hours, hold_max)
    zd = ind["zd"]
    in_window = ind["in_window"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = zd.notna()

    long_entry_cond = valid & in_window & (zd < -k_entry)
    short_entry_cond = valid & in_window & (zd > k_entry)

    zd_vals = zd.values
    long_cond_vals = long_entry_cond.values
    short_cond_vals = short_entry_cond.values
    valid_vals = valid.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    ent_long = np.zeros(n, dtype=bool)
    ext_long = np.zeros(n, dtype=bool)
    ent_short = np.zeros(n, dtype=bool)
    ext_short = np.zeros(n, dtype=bool)

    for i in range(n):
        z = zd_vals[i]
        is_valid = valid_vals[i]

        if position != 0:
            bars_in_trade += 1
            crossed_zero = is_valid and (
                (position == 1 and z >= 0) or (position == -1 and z <= 0)
            )
            timed_out = bars_in_trade >= hold_max

            if crossed_zero or timed_out:
                if position == 1:
                    ext_long[i] = True
                else:
                    ext_short[i] = True
                position = 0
                bars_in_trade = 0

        if position == 0:
            if long_cond_vals[i]:
                ent_long[i] = True
                position = 1
                bars_in_trade = 0
            elif short_cond_vals[i]:
                ent_short[i] = True
                position = -1
                bars_in_trade = 0

    entradas_largo = pd.Series(ent_long, index=idx)
    salidas_largo = pd.Series(ext_long, index=idx)
    entradas_corto = pd.Series(ent_short, index=idx)
    salidas_corto = pd.Series(ext_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto