import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_sig": (0.5, 2.5, "float"),
    "tgt_mult": (1.5, 4.0, "float"),
    "hold_bars": (2, 6, "int"),
}

BAR_SIGMA = 0.001498
BAR_MOVE = 0.001198
STOP_MOVE = 0.002995
DECISION_HOUR = 17


def indicators(df, drop_sig, tgt_mult, hold_bars):
    close = df["close"]
    ret2 = close.pct_change(2)
    hour = df.index.hour
    is_decision_hour = pd.Series(hour == DECISION_HOUR, index=df.index)

    threshold = -drop_sig * BAR_SIGMA
    out = pd.DataFrame(index=df.index)
    out["ret2"] = ret2
    out["is_decision_hour"] = is_decision_hour
    out["threshold"] = threshold
    out["target_price_mult"] = 1 + tgt_mult * BAR_MOVE
    out["stop_price_mult"] = 1 - STOP_MOVE
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, drop_sig, tgt_mult, hold_bars):
    close = df["close"]
    n = len(df)

    ret2 = close.pct_change(2)
    hour = df.index.hour
    is_decision_hour = (hour == DECISION_HOUR)

    threshold = -drop_sig * BAR_SIGMA
    raw_entry_cond = is_decision_hour & (ret2 <= threshold)

    target_mult = 1 + tgt_mult * BAR_MOVE
    stop_mult = 1 - STOP_MOVE
    max_hold = min(int(hold_bars), 6)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    cond_vals = raw_entry_cond.values

    in_position = False
    entry_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            price = close_vals[i]
            hit_target = price >= entry_price * target_mult
            hit_stop = price <= entry_price * stop_mult
            hit_time = bars_held >= max_hold

            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_held = 0
        else:
            if cond_vals[i] and not np.isnan(cond_vals[i] if isinstance(cond_vals[i], float) else 0) and cond_vals[i]:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits