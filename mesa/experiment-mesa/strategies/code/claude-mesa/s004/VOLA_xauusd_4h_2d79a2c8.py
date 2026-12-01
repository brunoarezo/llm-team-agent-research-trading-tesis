import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "coil_n": (3, 20, "int"),
    "comp_frac": (0.4, 0.95, "float"),
    "tgt_mult": (2.0, 12.0, "float"),
    "cooldown": (1, 10, "int"),
}


def indicators(df, coil_n, comp_frac, tgt_mult, cooldown):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    techo_s = high.rolling(coil_n).max().shift(1)
    suelo_s = low.rolling(coil_n).min().shift(1)
    h = techo_s - suelo_s
    mediana_h = h.rolling(100).median().shift(1)
    comp_ratio = h / mediana_h
    target_level = close + tgt_mult * h

    out = pd.DataFrame(
        {
            "techo_s": techo_s,
            "suelo_s": suelo_s,
            "h": h,
            "mediana_h": mediana_h,
            "comp_ratio": comp_ratio,
            "target_level": target_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, coil_n, comp_frac, tgt_mult, cooldown):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    techo_s = high.rolling(coil_n).max().shift(1)
    suelo_s = low.rolling(coil_n).min().shift(1)
    h = techo_s - suelo_s
    mediana_h = h.rolling(100).median().shift(1)

    n = len(df)
    close_v = close.to_numpy()
    techo_v = techo_s.to_numpy()
    suelo_v = suelo_s.to_numpy()
    h_v = h.to_numpy()
    mediana_v = mediana_h.to_numpy()
    hour_v = df.index.hour.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_idx = -1
    stop_level = 0.0
    target_level = 0.0
    last_exit_idx = -10 ** 9
    pending_close_at = None

    for t in range(n):
        if in_pos:
            if pending_close_at is not None:
                if t == pending_close_at:
                    exits[t] = True
                    in_pos = False
                    last_exit_idx = t
                    pending_close_at = None
                continue

            j = t
            cond_time = (j - entry_idx) >= 320
            cond_stop = close_v[j] < stop_level
            cond_target = close_v[j] >= target_level

            if cond_stop or cond_target or cond_time:
                if hour_v[j] == 0 and j + 1 < n:
                    pending_close_at = j + 1
                else:
                    exits[j] = True
                    in_pos = False
                    last_exit_idx = j
            continue
        else:
            if hour_v[t] == 0:
                continue
            if (t - last_exit_idx) < cooldown:
                continue
            hh = h_v[t]
            mm = mediana_v[t]
            if math.isnan(hh) or math.isnan(mm):
                continue
            if hh <= comp_frac * mm and close_v[t] > techo_v[t]:
                entries[t] = True
                in_pos = True
                entry_idx = t
                stop_level = suelo_v[t]
                target_level = close_v[t] + tgt_mult * hh

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s