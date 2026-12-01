import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_low": (10, 40, "int"),
    "exit_frac": (0.3, 0.7, "float"),
    "stop_frac": (0.3, 1.2, "float"),
    "hold_max": (8, 34, "int"),
}


def indicators(df, n_low, exit_frac, stop_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rolling_min_close = close.rolling(window=n_low, min_periods=n_low).min()
    chan_hi = high.rolling(window=n_low, min_periods=n_low).max()
    chan_lo = low.rolling(window=n_low, min_periods=n_low).min()
    chan_range = chan_hi - chan_lo

    is_ordinal_min = (close == rolling_min_close)

    is_midnight = df.index.hour == 0

    out = pd.DataFrame(index=df.index)
    out["rolling_min_close"] = rolling_min_close
    out["chan_hi"] = chan_hi
    out["chan_lo"] = chan_lo
    out["chan_range"] = chan_range
    out["is_ordinal_min"] = is_ordinal_min
    out["is_midnight"] = is_midnight
    out["exit_level"] = chan_lo + exit_frac * chan_range
    out["stop_level"] = chan_lo - stop_frac * chan_range
    return out


def generate_signals(df, n_low, exit_frac, stop_frac, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_low, exit_frac, stop_frac, hold_max)
    is_ordinal_min = ind["is_ordinal_min"].to_numpy()
    is_midnight = ind["is_midnight"].to_numpy()
    chan_lo_arr = ind["chan_lo"].to_numpy()
    chan_range_arr = ind["chan_range"].to_numpy()
    close_arr = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    chan_lo = np.nan
    chan_range = np.nan

    for t in range(n):
        if not in_position:
            if np.isnan(chan_lo_arr[t]) or np.isnan(chan_range_arr[t]):
                continue
            if is_ordinal_min[t] and not is_midnight[t]:
                entries[t] = True
                in_position = True
                entry_idx = t
                chan_lo = chan_lo_arr[t]
                chan_range = chan_range_arr[t]
        else:
            u = t
            bars_held = u - entry_idx
            stop_level = chan_lo - stop_frac * chan_range
            exit_level = chan_lo + exit_frac * chan_range

            stop_hit = close_arr[u] <= stop_level
            recover_hit = close_arr[u] >= exit_level
            time_hit = bars_held >= hold_max

            if stop_hit or recover_hit or time_hit:
                if is_midnight[u]:
                    # defer execution to next bar's close
                    nxt = u + 1
                    if nxt < n:
                        exits[nxt] = True
                    else:
                        exits[u] = True
                    in_position = False
                    entry_idx = -1
                    chan_lo = np.nan
                    chan_range = np.nan
                else:
                    exits[u] = True
                    in_position = False
                    entry_idx = -1
                    chan_lo = np.nan
                    chan_range = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s