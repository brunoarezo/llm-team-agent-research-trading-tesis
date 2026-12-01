import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_bars": (4, 24, "int"),
    "slow_bars": (24, 96, "int"),
    "confirm_bars": (1, 5, "int"),
    "max_hold_bars": (40, 220, "int"),
}


def indicators(df, fast_bars, slow_bars, confirm_bars, max_hold_bars):
    close = df["close"]

    r_fast = close / close.shift(fast_bars) - 1.0
    r_slow = close / close.shift(slow_bars) - 1.0

    fast_neg = (r_fast < 0).astype(int)
    fast_neg_streak = fast_neg.groupby((fast_neg != fast_neg.shift()).cumsum()).cumcount() + 1
    fast_neg_streak = fast_neg_streak.where(fast_neg == 1, 0)

    out = pd.DataFrame(index=df.index)
    out["r_fast"] = r_fast
    out["r_slow"] = r_slow
    out["fast_neg_streak"] = fast_neg_streak
    return out


def _consecutive_true_count(bool_series):
    # Cantidad de True consecutivos terminando en cada posición (sin mirar al futuro).
    grp = (bool_series != bool_series.shift()).cumsum()
    counts = bool_series.groupby(grp).cumcount() + 1
    return counts.where(bool_series, 0)


def generate_signals(df, fast_bars, slow_bars, confirm_bars, max_hold_bars):
    close = df["close"]

    r_fast = close / close.shift(fast_bars) - 1.0
    r_slow = close / close.shift(slow_bars) - 1.0

    r_fast = r_fast.fillna(0.0)
    r_slow = r_slow.fillna(0.0)

    fast_pos = r_fast > 0
    slow_pos = r_slow > 0
    fast_neg = r_fast < 0
    slow_neg = r_slow < 0

    fast_neg_run = _consecutive_true_count(fast_neg)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    fast_pos_arr = fast_pos.to_numpy()
    slow_pos_arr = slow_pos.to_numpy()
    slow_neg_arr = slow_neg.to_numpy()
    fast_neg_run_arr = fast_neg_run.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if fast_pos_arr[i] and slow_pos_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            exit_now = False

            # Salida inmediata si se pierde el horizonte largo.
            if slow_neg_arr[i]:
                exit_now = True

            # Salida por histéresis: confirm_bars cierres consecutivos con r_fast < 0.
            if fast_neg_run_arr[i] >= confirm_bars:
                exit_now = True

            # Tope de tenencia.
            if bars_held >= max_hold_bars:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits