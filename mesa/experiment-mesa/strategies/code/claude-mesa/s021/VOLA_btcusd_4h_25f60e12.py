import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "e": (1.0, 3.5, "float"),
    "cl": (0.15, 0.45, "float"),
    "hold": (3, 18, "int"),
}


def indicators(df, e, cl, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=14, min_periods=14).mean()
    atr_prev = atr.shift(1)

    rng = high - low

    cond = (rng >= e * atr_prev) & (close <= (low + cl * rng))
    cond = cond.fillna(False)

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["range"] = rng
    out["range_over_atr"] = rng / atr_prev
    out["close_pos_in_range"] = (close - low) / rng.replace(0, np.nan)
    out["condition"] = cond.astype(float)

    return out


def generate_signals(df, e, cl, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    n = len(df)

    ind = indicators(df, e, cl, hold)
    cond = ind["condition"].astype(bool)

    cond_prev = cond.shift(1).fillna(False)
    cross = cond & (~cond_prev)

    is_midnight = (df.index.hour == 0)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_vals = low.values
    cond_vals = cross.values
    midnight_vals = is_midnight

    in_position = False
    entry_idx = -1
    P0 = A0 = L0 = np.nan
    stop_pending = False
    stop_trigger_idx = -1

    atr_prev_vals = ind["atr_prev"].values

    for i in range(n):
        if not in_position:
            if cond_vals[i] and not midnight_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                P0 = close_vals[i]
                A0 = atr_prev_vals[i] if not math.isnan(atr_prev_vals[i]) else 0.0
                L0 = low_vals[i]
                stop_pending = False
        else:
            bars_held = i - entry_idx
            stop_level = L0 - 2.5 * A0 if A0 and not math.isnan(A0) else -np.inf
            hit_stop_now = close_vals[i] <= stop_level
            hit_hold_now = bars_held >= hold

            if stop_pending:
                # Deferred exit from a previous midnight bar: exit now unconditionally.
                exits.iloc[i] = True
                in_position = False
                stop_pending = False
                continue

            if hit_stop_now or hit_hold_now:
                if midnight_vals[i]:
                    stop_pending = True
                else:
                    exits.iloc[i] = True
                    in_position = False

    return entries, exits