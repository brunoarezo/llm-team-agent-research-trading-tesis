import numpy as np
import pandas as pd

PARAM_SPACE = {
    "m_anchor": (20, 200, "int"),
    "z_entry": (0.4, 1.8, "float"),
    "g_frac": (0.0, 0.6, "float"),
    "hold_max": (15, 80, "int"),
}

_STD_WINDOW = 500


def indicators(df, m_anchor, z_entry, g_frac, hold_max):
    close = df["close"]

    a = close.rolling(window=m_anchor, min_periods=m_anchor).mean()
    d = close / a - 1.0

    d_shifted = d.shift(1)
    md = d_shifted.rolling(window=_STD_WINDOW, min_periods=_STD_WINDOW).mean()
    sd = d_shifted.rolling(window=_STD_WINDOW, min_periods=_STD_WINDOW).std(ddof=0)

    dz = (d - md) / sd
    dz = dz.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df.index)
    out["anchor_mean"] = a
    out["d_raw"] = d
    out["md"] = md
    out["sd"] = sd
    out["dz"] = dz
    return out


def generate_signals(df, m_anchor, z_entry, g_frac, hold_max):
    ind = indicators(df, m_anchor, z_entry, g_frac, hold_max)
    dz = ind["dz"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    dz_vals = dz.to_numpy()

    is_midnight = np.zeros(n, dtype=bool)
    try:
        hours = df.index.hour
        is_midnight = (hours == 0)
    except Exception:
        is_midnight = np.zeros(n, dtype=bool)

    entry_level = -z_entry
    exit_level = -g_frac * z_entry

    in_position = False
    entry_idx = -1

    for i in range(n):
        val = dz_vals[i]

        if in_position:
            bars_held = i - entry_idx
            if bars_held <= 0:
                continue

            exit_cond = False
            if not np.isnan(val) and val >= exit_level:
                exit_cond = True
            if bars_held >= hold_max:
                exit_cond = True

            if exit_cond:
                if is_midnight[i]:
                    continue
                exits[i] = True
                in_position = False
                entry_idx = -1
        else:
            if np.isnan(val):
                continue
            if val < entry_level:
                if is_midnight[i]:
                    continue
                entries[i] = True
                in_position = True
                entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits