import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m_anchor": (30, 160, "int"),
    "z_entry": (1.6, 2.5, "float"),
    "g_exit": (0.0, 0.5, "float"),
    "hold_max": (20, 70, "int"),
}

SD_WINDOW = 500


def indicators(df, m_anchor, z_entry, g_exit, hold_max):
    close = df["close"]
    anchor = close.rolling(window=m_anchor, min_periods=m_anchor).mean()
    resid = close / anchor - 1.0
    sd = resid.rolling(window=SD_WINDOW, min_periods=SD_WINDOW).std()
    sd_prev = sd.shift(1)

    out = pd.DataFrame(index=df.index)
    out["anchor"] = anchor
    out["resid"] = resid
    out["sd_prev"] = sd_prev
    out["entry_threshold"] = -z_entry * sd_prev
    out["exit_threshold"] = -g_exit * sd_prev
    return out


def generate_signals(df, m_anchor, z_entry, g_exit, hold_max):
    ind = indicators(df, m_anchor, z_entry, g_exit, hold_max)
    resid = ind["resid"]
    sd_prev = ind["sd_prev"]

    is_midnight = df.index.hour == 0

    entry_cond = (resid < -z_entry * sd_prev) & sd_prev.notna() & resid.notna()
    exit_cond = (resid >= -g_exit * sd_prev) & sd_prev.notna() & resid.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond_arr = entry_cond.to_numpy()
    exit_cond_arr = exit_cond.to_numpy()
    is_midnight_arr = np.asarray(is_midnight)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            time_exit = bars_in_position >= hold_max
            cond_exit_here = exit_cond_arr[i] or time_exit
            if cond_exit_here:
                if is_midnight_arr[i]:
                    # defer exit to next bar (04:00); do not execute here
                    continue
                else:
                    exits[i] = True
                    in_position = False
                    bars_in_position = 0
        else:
            if entry_cond_arr[i]:
                if is_midnight_arr[i]:
                    # not allowed to open at midnight; re-check next bar
                    continue
                else:
                    entries[i] = True
                    in_position = True
                    bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits