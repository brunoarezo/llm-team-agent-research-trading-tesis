import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_look": (4, 12, "int"),
    "n_atr": (5, 30, "int"),
    "k_ext": (0.8, 3.0, "float"),
    "k_fade": (0.3, 0.9, "float"),
    "k_stop": (0.5, 2.5, "float"),
}


def _atr(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, n_look, n_atr, k_ext, k_fade, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    atr = _atr(df, n_atr)
    atr_pct = atr / close

    ret_n = close / close.shift(n_look) - 1.0

    ext_threshold = -k_ext * atr_pct

    vol_max_n = volume.rolling(window=n_look, min_periods=n_look).max()
    vol_ratio = volume / vol_max_n

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    range_high_n = high.rolling(window=n_look, min_periods=n_look).max()
    range_low_entry = low - k_stop * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["ret_n"] = ret_n
    out["ext_threshold"] = ext_threshold
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["range_high_n"] = range_high_n
    out["range_low_entry"] = range_low_entry
    return out


def generate_signals(df, n_look, n_atr, k_ext, k_fade, k_stop):
    ind = indicators(df, n_look, n_atr, k_ext, k_fade, k_stop)

    idx = df.index
    session_date = pd.Series(idx.date, index=idx)
    is_first_bar_of_session = session_date != session_date.shift(1)
    is_last_bar_of_session = session_date != session_date.shift(-1)

    cond_ext = ind["ret_n"] < ind["ext_threshold"]
    cond_fade = ind["vol_ratio"] < k_fade
    cond_close_upper_half = ind["close_pos"] > 0.5

    entries = (
        cond_ext
        & cond_fade
        & cond_close_upper_half
        & (~is_first_bar_of_session)
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=idx)

    in_position = False
    entry_i = -1
    entry_low = np.nan
    range_high_target = np.nan
    stop_level = np.nan

    close_vals = df["close"].values
    entries_vals = entries.values
    last_bar_vals = is_last_bar_of_session.values
    range_high_vals = ind["range_high_n"].values
    range_low_entry_vals = ind["range_low_entry"].values
    low_vals = df["low"].values

    hold_max = n_look * 3

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            hit_target = close_vals[i] > range_high_target
            hit_stop = close_vals[i] < stop_level
            end_of_session = last_bar_vals[i]
            timed_out = bars_held >= hold_max

            if hit_target or hit_stop or end_of_session or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_i = i
            entry_low = low_vals[i]
            range_high_target = range_high_vals[i]
            stop_level = range_low_entry_vals[i]

    return entries, exits