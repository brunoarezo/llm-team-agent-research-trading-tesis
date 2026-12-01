import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (40, 110, "int"),
    "q": (0.1, 0.4, "float"),
}


def _operable_mask(df):
    return df.index.hour != 0


def _kth_value_from_window(arr, k_pos, descending):
    # arr: 1D numpy array of window values (most recent last), no NaN
    if descending:
        sorted_arr = np.sort(arr)[::-1]
    else:
        sorted_arr = np.sort(arr)
    idx = k_pos - 1
    if idx < 0:
        idx = 0
    if idx >= len(sorted_arr):
        idx = len(sorted_arr) - 1
    return sorted_arr[idx]


def indicators(df, n, q):
    close = df["close"]
    operable = _operable_mask(df)

    op_close = close.where(operable, np.nan)

    m = max(1, round(n / 2))
    k_in = max(1, round(q * n))
    k_out = max(1, round(q * m))

    n_vals = op_close.to_numpy(dtype=float)
    length = len(n_vals)

    c_level = np.full(length, np.nan)
    d_level = np.full(length, np.nan)

    for i in range(length):
        # entry window: n operable closes strictly before i
        start_in = max(0, i - n)
        window_in = n_vals[start_in:i]
        window_in = window_in[~np.isnan(window_in)]
        if len(window_in) >= 1:
            k_use = min(k_in, len(window_in))
            c_level[i] = _kth_value_from_window(window_in, k_use, descending=True)

        start_out = max(0, i - m)
        window_out = n_vals[start_out:i]
        window_out = window_out[~np.isnan(window_out)]
        if len(window_out) >= 1:
            k_use_o = min(k_out, len(window_out))
            d_level[i] = _kth_value_from_window(window_out, k_use_o, descending=False)

    out = pd.DataFrame(index=df.index)
    out["c_level"] = c_level
    out["d_level"] = d_level
    out["close"] = close
    return out


def generate_signals(df, n, q):
    ind = indicators(df, n, q)
    close = df["close"]
    operable = _operable_mask(df)

    c_level = ind["c_level"]
    d_level = ind["d_level"]

    raw_entry = (close > c_level) & c_level.notna()
    raw_exit = (close < d_level) & d_level.notna()

    # defer signals that fall on non-operable (00:00) bars to the next bar
    idx = df.index
    length = len(idx)

    entries = np.zeros(length, dtype=bool)
    exits = np.zeros(length, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    raw_exit_arr = raw_exit.to_numpy()
    operable_arr = operable.to_numpy() if hasattr(operable, "to_numpy") else np.asarray(operable)

    pending_entry = False
    pending_exit = False

    for i in range(length):
        fire_entry = pending_entry or raw_entry_arr[i]
        fire_exit = pending_exit or raw_exit_arr[i]
        pending_entry = False
        pending_exit = False

        if fire_entry:
            if operable_arr[i]:
                entries[i] = True
            else:
                pending_entry = True

        if fire_exit:
            if operable_arr[i]:
                exits[i] = True
            else:
                pending_exit = True

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)

    # cycle budget: force exit after 6*n bars since entry (simulated via position tracking)
    budget = 6 * n
    in_position = False
    bars_since_entry = 0

    final_entries = np.zeros(length, dtype=bool)
    final_exits = np.zeros(length, dtype=bool)

    ent_arr = entries_s.to_numpy()
    ext_arr = exits_s.to_numpy()

    for i in range(length):
        if not in_position:
            if ent_arr[i]:
                final_entries[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            if ext_arr[i]:
                final_exits[i] = True
                in_position = False
            elif bars_since_entry >= budget:
                final_exits[i] = True
                in_position = False

    final_entries_s = pd.Series(final_entries, index=idx)
    final_exits_s = pd.Series(final_exits, index=idx)

    return final_entries_s, final_exits_s