import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "s_log": (0.015, 0.06, "float"),
    "n_up": (1, 3, "int"),
    "n_dn": (1, 2, "int"),
    "w_look": (12, 48, "int"),
    "hold_max": (12, 48, "int"),
}


def indicators(df, s_log, n_up, n_dn, w_look, hold_max):
    close = df["close"].astype(float)

    log_close = np.log(close)
    b = np.floor(log_close / s_log)

    b_prev = b.shift(1)

    b_low = b_prev.rolling(window=w_look, min_periods=w_look).min()

    rise_from_low = b - b_low

    hour = df.index.hour
    is_midnight = pd.Series(hour == 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["log_close"] = log_close
    out["brick"] = b
    out["brick_low_window"] = b_low
    out["rise_from_low"] = rise_from_low
    out["is_midnight"] = is_midnight.astype(float)

    return out


def generate_signals(df, s_log, n_up, n_dn, w_look, hold_max):
    close = df["close"].astype(float)
    n = len(df)

    ind = indicators(df, s_log, n_up, n_dn, w_look, hold_max)
    b = ind["brick"].values
    rise_from_low = ind["rise_from_low"].values
    is_midnight = ind["is_midnight"].values.astype(bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    b_max_since_entry = -np.inf

    deferred_entry_check = False
    deferred_exit_check = False

    for t in range(n):
        rise_ok = (not np.isnan(rise_from_low[t])) and (rise_from_low[t] >= n_up)

        if in_position:
            bars_since_entry += 1
            if b[t] > b_max_since_entry:
                b_max_since_entry = b[t]

            drawdown_trigger = (b[t] <= b_max_since_entry - n_dn)
            time_trigger = (bars_since_entry >= hold_max)
            exit_condition = drawdown_trigger or time_trigger

            if exit_condition:
                if is_midnight[t]:
                    deferred_exit_check = True
                else:
                    exits[t] = True
                    in_position = False
                    bars_since_entry = 0
                    b_max_since_entry = -np.inf
                    deferred_exit_check = False
            elif deferred_exit_check:
                # previous bar's exit was deferred due to midnight; this is the
                # 04:00 bar. Re-check condition using current state (already
                # evaluated above as exit_condition, which was False here, so
                # nothing to do). If exit_condition were True it would have
                # been handled above.
                deferred_exit_check = False
        else:
            if rise_ok:
                if is_midnight[t]:
                    deferred_entry_check = True
                else:
                    entries[t] = True
                    in_position = True
                    bars_since_entry = 0
                    b_max_since_entry = b[t]
                    deferred_entry_check = False
            elif deferred_entry_check:
                deferred_entry_check = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s