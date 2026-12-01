import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_run": (2, 7, "int"),
    "n_ref": (30, 110, "int"),
    "rec": (1.0, 3.0, "float"),
    "hold_max": (30, 110, "int"),
}


def indicators(df, k_run, n_ref, rec, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr100 = tr.rolling(window=100, min_periods=100).mean().shift(1)
    u = 3.0 * atr100

    down_streak = (close < prev_close).astype(int)
    streak_count = pd.Series(0, index=df.index, dtype=float)
    run = 0
    vals = down_streak.values
    out = np.zeros(len(df))
    for i in range(len(df)):
        if vals[i] == 1:
            run += 1
        else:
            run = 0
        out[i] = run
    streak_count = pd.Series(out, index=df.index)
    racha_ok = streak_count.shift(1) >= k_run

    l0 = low.shift(1).rolling(window=n_ref, min_periods=n_ref).min()

    giro = close > prev_close

    out_df = pd.DataFrame({
        "tr": tr,
        "atr100": atr100,
        "u_scale": u,
        "streak_count": streak_count,
        "racha_ok": racha_ok,
        "l0": l0,
        "giro": giro,
    }, index=df.index)

    return out_df


def generate_signals(df, k_run, n_ref, rec, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, k_run, n_ref, rec, hold_max)
    racha_ok = ind["racha_ok"].fillna(False)
    giro = ind["giro"].fillna(False)
    l0 = ind["l0"]
    u = ind["u_scale"]

    entry_cond = (racha_ok & giro & l0.notna() & u.notna() & (u > 0)).values
    close_vals = close.values
    l0_vals = l0.values
    u_vals = u.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    E = np.nan
    L0_f = np.nan
    U_f = np.nan

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            stop_level = L0_f - 0.25 * U_f
            target_level = E + rec * U_f

            hit_stop = close_vals[t] <= stop_level
            hit_target = close_vals[t] >= target_level
            hit_time = bars_held >= hold_max

            if hit_stop:
                exits[t] = True
                in_position = False
            elif hit_target:
                exits[t] = True
                in_position = False
            elif hit_time:
                exits[t] = True
                in_position = False
        else:
            if entry_cond[t]:
                entries[t] = True
                in_position = True
                entry_idx = t
                E = close_vals[t]
                L0_f = l0_vals[t]
                U_f = u_vals[t]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits