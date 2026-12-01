import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fix_leg_k": (0.0, 1.0, "float"),
    "atr_n": (10, 80, "int"),
    "hold_bars": (3, 12, "int"),
}


def _compute_core(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    hour = df.index.hour

    # Bar containing the AM fix (10:30 London) -> 2h bar starting at 10:00.
    am_fix_mask = pd.Series(hour == 10, index=df.index)
    # Bar containing the PM fix (15:00 London) -> 2h bar starting at 14:00.
    pm_fix_mask = pd.Series(hour == 14, index=df.index)

    # Anchor close = close of the most recent AM-fix bar seen so far (no lookahead).
    am_anchor_close = close.where(am_fix_mask)
    am_anchor_close = am_anchor_close.ffill()
    # Only valid once at least one AM-fix bar has occurred before/at current bar.
    am_anchor_valid = am_anchor_close.notna()

    leg_move = close - am_anchor_close

    return atr, hour, am_fix_mask, pm_fix_mask, am_anchor_close, am_anchor_valid, leg_move


def indicators(df, fix_leg_k, atr_n, hold_bars):
    atr, hour, am_fix_mask, pm_fix_mask, am_anchor_close, am_anchor_valid, leg_move = _compute_core(
        df, atr_n
    )

    threshold = -fix_leg_k * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["hour"] = hour
    out["am_fix_bar"] = am_fix_mask
    out["pm_fix_bar"] = pm_fix_mask
    out["am_anchor_close"] = am_anchor_close
    out["leg_move"] = leg_move
    out["leg_threshold"] = threshold
    out["leg_pushed_down"] = leg_move <= threshold
    return out


def generate_signals(df, fix_leg_k, atr_n, hold_bars):
    atr, hour, am_fix_mask, pm_fix_mask, am_anchor_close, am_anchor_valid, leg_move = _compute_core(
        df, atr_n
    )

    threshold = -fix_leg_k * atr
    atr_valid = atr.notna()

    entry_cond = pm_fix_mask & am_anchor_valid & atr_valid & (leg_move <= threshold)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    am_arr = am_fix_mask.to_numpy()
    entry_positions = np.flatnonzero(entry_cond.to_numpy())

    last_exit_pos = -1
    for i in entry_positions:
        # Avoid stacking a new entry while a previous trade's exit hasn't occurred yet.
        if i <= last_exit_pos:
            continue

        entries[i] = True

        max_j = min(i + hold_bars, n - 1)
        exit_pos = max_j
        for j in range(i + 1, max_j + 1):
            if am_arr[j]:
                exit_pos = j
                break

        exits[exit_pos] = True
        last_exit_pos = exit_pos

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits