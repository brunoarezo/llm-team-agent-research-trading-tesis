import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_g": (8, 12, "int"),
    "g_min": (0.54, 0.62, "float"),
    "hold_max": (12, 20, "int"),
}


def indicators(df, n_g, g_min, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = (high - low)
    recov = (close - low)

    sum_rng = rng.rolling(n_g).sum()
    sum_recov = recov.rolling(n_g).sum()

    g = sum_recov / sum_rng.replace(0, np.nan)
    g = g.clip(0, 1)

    r30 = rng.rolling(30).mean()

    drop_mag = close.shift(n_g) - close

    out = pd.DataFrame(index=df.index)
    out["g"] = g
    out["r30"] = r30
    out["drop_mag"] = drop_mag
    out["sum_rng"] = sum_rng
    return out


def generate_signals(df, n_g, g_min, hold_max):
    ind = indicators(df, n_g, g_min, hold_max)
    g = ind["g"]
    r30 = ind["r30"]
    drop_mag = ind["drop_mag"]
    sum_rng = ind["sum_rng"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_midnight = df.index.hour == 0

    g_cross_up = (g >= g_min) & (g.shift(1) < g_min)
    valid = sum_rng > 0
    magnitude_ok = drop_mag >= (1.2 * r30)

    signal_t = g_cross_up & valid & magnitude_ok & g.notna() & r30.notna() & drop_mag.notna()

    in_position = False
    entry_idx = None
    entry_close = None
    r30_entry = None
    bars_held = 0

    pending_signal = False

    for i in range(n):
        if in_position:
            bars_held += 1
            is_mid = is_midnight[i]

            target_hit = close.iloc[i] >= (entry_close + 1.0 * r30_entry)
            time_hit = bars_held >= hold_max

            if (target_hit or time_hit) and not is_mid:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                entry_close = None
                r30_entry = None
                bars_held = 0
            continue

        if pending_signal:
            if not is_midnight[i]:
                if close.iloc[i] >= (entry_close_pending + 1.0 * r30_pending):
                    pending_signal = False
                else:
                    entries.iloc[i] = True
                    in_position = True
                    entry_close = df["open"].iloc[i]
                    r30_entry = r30_pending
                    bars_held = 0
                    pending_signal = False
                continue

        if i > 0 and signal_t.iloc[i - 1] and not in_position and not pending_signal:
            if i < n:
                exec_idx = i
                if is_midnight[exec_idx]:
                    pending_signal = True
                    entry_close_pending = df["open"].iloc[exec_idx]
                    r30_pending = r30.iloc[i - 1]
                else:
                    entries.iloc[exec_idx] = True
                    in_position = True
                    entry_close = df["open"].iloc[exec_idx]
                    r30_entry = r30.iloc[i - 1]
                    bars_held = 0

    return entries, exits