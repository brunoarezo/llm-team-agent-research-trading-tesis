import numpy as np
import pandas as pd

PARAM_SPACE = {
    "drop_pct": (1.3, 1.6, "float"),
    "hold_bars": (3, 5, "int"),
}


def indicators(df, drop_pct, hold_bars):
    hour = df.index.hour
    close = df["close"]

    is_h20 = pd.Series(hour == 20, index=df.index)

    close_prev_ref = close.shift(6)

    r24 = close / close_prev_ref - 1.0
    r24 = r24.where(is_h20)

    out = pd.DataFrame(index=df.index)
    out["is_h20"] = is_h20
    out["close_prev_ref"] = close_prev_ref
    out["r24"] = r24
    out["drop_threshold"] = -drop_pct / 100.0
    return out


def generate_signals(df, drop_pct, hold_bars):
    n = len(df)
    hour = df.index.hour
    close = df["close"]

    is_h20 = (hour == 20)
    is_h00 = (hour == 0)

    close_prev_ref = close.shift(6)
    r24 = close / close_prev_ref - 1.0

    threshold = -drop_pct / 100.0

    close_vals = close.to_numpy()
    close_prev_ref_vals = close_prev_ref.to_numpy()
    r24_vals = r24.to_numpy()
    is_h20_vals = np.asarray(is_h20)
    is_h00_vals = np.asarray(is_h00)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_price = np.nan
    held_bars = 0

    for i in range(n):
        if in_position:
            is_operable = not is_h00_vals[i]
            if is_operable:
                held_bars += 1
                reverted = (not np.isnan(close_vals[i])) and (close_vals[i] >= target_price)
                if reverted or held_bars >= hold_bars:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                    target_price = np.nan
                    held_bars = 0
            continue

        if is_h20_vals[i] and not is_h00_vals[i]:
            r = r24_vals[i]
            ref = close_prev_ref_vals[i]
            if (not np.isnan(r)) and (not np.isnan(ref)) and r <= threshold:
                entries[i] = True
                in_position = True
                entry_idx = i
                target_price = ref
                held_bars = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s