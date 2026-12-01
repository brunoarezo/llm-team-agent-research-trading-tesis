import numpy as np
import pandas as pd

PARAM_SPACE = {
    "move_n": (3, 20, "int"),
    "vol_win": (20, 150, "int"),
    "k_entry": (1.0, 3.0, "float"),
    "ratio_cap": (0.1, 0.6, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, move_n, vol_win, k_entry, ratio_cap, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    rb = log_a - log_a.shift(move_n)
    rw = log_b - log_b.shift(move_n)

    s = rb - rw
    std_s = s.rolling(vol_win, min_periods=vol_win).std()
    zs = s / std_s

    abs_rb = rb.abs()
    abs_rw = rw.abs()
    min_abs = pd.concat([abs_rb, abs_rw], axis=1).min(axis=1)
    max_abs = pd.concat([abs_rb, abs_rw], axis=1).max(axis=1)

    unilateral = (min_abs < ratio_cap * max_abs) & (rb * rw >= 0) & (max_abs > 0)

    out = pd.DataFrame(index=df_a.index)
    out["rb"] = rb
    out["rw"] = rw
    out["s"] = s
    out["std_s"] = std_s
    out["zs"] = zs
    out["unilateral"] = unilateral
    return out


def generate_signals(df_a, df_b, move_n, vol_win, k_entry, ratio_cap, hold_max):
    ind = indicators(df_a, df_b, move_n, vol_win, k_entry, ratio_cap, hold_max)
    zs = ind["zs"]
    unilateral = ind["unilateral"]

    valid = zs.notna()

    raw_long_entry = valid & unilateral & (zs < -k_entry)
    raw_short_entry = valid & unilateral & (zs > k_entry)

    cross_zero = valid & (
        ((zs >= 0) & (zs.shift(1) < 0)) | ((zs <= 0) & (zs.shift(1) > 0))
    )

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    rl = raw_long_entry.to_numpy()
    rs = raw_short_entry.to_numpy()
    cz = cross_zero.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if rl[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif rs[i]:
                position = -1
                bars_in_pos = 0
                es[i] = True
        else:
            bars_in_pos += 1
            should_exit = cz[i] or (bars_in_pos >= hold_max)
            if should_exit:
                if position == 1:
                    xl[i] = True
                else:
                    xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short