import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (20, 220, "int"),
    "q": (0.03, 0.15, "float"),
    "hold": (25, 90, "int"),
}


def _broker_hour(index):
    return pd.Series(index.hour, index=index)


def indicators(df, n, q, hold):
    close = df["close"]

    rank = max(2, int(round(q * n)))

    def level_func(window):
        if len(window) < rank:
            return np.nan
        sorted_vals = np.sort(window.values)[::-1]
        return sorted_vals[rank - 1]

    nivel = close.shift(1).rolling(window=n, min_periods=n).apply(
        level_func, raw=False
    )

    w = min(3 * n, 180)
    stop_level = close.shift(1).rolling(window=w, min_periods=w).min()

    out = pd.DataFrame(index=df.index)
    out["nivel"] = nivel
    out["stop_level"] = stop_level
    out["rank"] = rank
    out["w"] = w
    return out


def generate_signals(df, n, q, hold):
    close = df["close"]
    idx = df.index

    ind = indicators(df, n, q, hold)
    nivel = ind["nivel"]
    stop_level = ind["stop_level"]

    broker_hour = pd.Series(idx.hour, index=idx)
    session_ok = broker_hour.isin([10, 11, 12, 13, 14, 15, 16, 17])

    raw_entries = (close > nivel) & session_ok & nivel.notna()

    n_bars = len(df)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    hold_cap = min(hold, 170)
    w = min(3 * n, 180)

    in_position = False
    entry_i = -1
    stop_ref = np.nan

    entries_arr = raw_entries.values
    session_arr = session_ok.values
    close_arr = close.values
    stop_level_arr = stop_level.values

    entries_out = np.zeros(n_bars, dtype=bool)
    exits_out = np.zeros(n_bars, dtype=bool)

    i = 0
    while i < n_bars:
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                entry_i = i
                stop_ref = stop_level_arr[i]
        else:
            holding_due = (i - entry_i) >= hold_cap
            stop_due = (
                not np.isnan(stop_ref)
                and not np.isnan(close_arr[i])
                and close_arr[i] < stop_ref
            )
            if (holding_due or stop_due) and session_arr[i]:
                exits_out[i] = True
                in_position = False
                entry_i = -1
                stop_ref = np.nan
        i += 1

    entries = pd.Series(entries_out, index=idx)
    exits = pd.Series(exits_out, index=idx)

    return entries, exits