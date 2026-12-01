import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drift_thr": (0.003, 0.03, "float"),
    "hold_bars": (4, 48, "int"),
    "h_ref": (12, 23, "int"),
    "h_entry": (0, 11, "int"),
}


def _friday_ref_close(df, h_ref):
    idx = df.index
    is_friday_ref = (idx.dayofweek == 4) & (idx.hour == h_ref)
    ref_close = pd.Series(np.where(is_friday_ref, df["close"].values, np.nan), index=idx)
    ref_close = ref_close.ffill()
    return ref_close


def indicators(df, drift_thr, hold_bars, h_ref, h_entry):
    ref_close = _friday_ref_close(df, h_ref)
    prev_close = df["close"].shift(1)
    weekend_return = (prev_close - ref_close) / ref_close

    idx = df.index
    is_monday_entry = (idx.dayofweek == 0) & (idx.hour == h_entry)

    out = pd.DataFrame(index=df.index)
    out["ref_close"] = ref_close
    out["prev_close"] = prev_close
    out["weekend_return"] = weekend_return
    out["is_monday_entry_bar"] = is_monday_entry.astype(int)
    return out


def generate_signals(df, drift_thr, hold_bars, h_ref, h_entry):
    ind = indicators(df, drift_thr, hold_bars, h_ref, h_entry)

    idx = df.index
    is_monday_entry = (idx.dayofweek == 0) & (idx.hour == h_entry)

    weekend_return = ind["weekend_return"]
    ref_close = ind["ref_close"]

    entries = is_monday_entry & (weekend_return < -drift_thr)
    entries = entries.fillna(False)

    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    ref_close_arr = ref_close.to_numpy()
    n = len(df)

    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    ref_at_entry = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            recovered = (not np.isnan(ref_at_entry)) and (close_arr[i] > ref_at_entry)
            if bars_held >= hold_bars or recovered:
                exits[i] = True
                in_position = False
                ref_at_entry = np.nan
                bars_held = 0

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_held = 0
            ref_at_entry = ref_close_arr[i]

    exits = pd.Series(exits, index=df.index)

    return entries, exits