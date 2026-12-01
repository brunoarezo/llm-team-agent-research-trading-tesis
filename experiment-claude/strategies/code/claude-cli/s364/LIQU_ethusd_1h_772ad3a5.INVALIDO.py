import numpy as np
import pandas as pd

PARAM_SPACE = {
    "drop_pct": (0.02, 0.10, "float"),
    "vol_mult": (1.5, 5.0, "float"),
    "vol_n": (10, 60, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, drop_pct, vol_mult, vol_n, hold_max):
    out = pd.DataFrame(index=df.index)

    ret = df["close"] / df["open"] - 1.0
    vol_ma = df["volume"].rolling(window=int(vol_n), min_periods=int(vol_n)).mean()
    vol_ma_prev = vol_ma.shift(1)
    vol_prev = df["volume"].shift(1)
    ret_prev = ret.shift(1)
    open_prev = df["open"].shift(1)
    low_prev = df["low"].shift(1)

    is_capitulation_prev = (ret_prev < -drop_pct) & (vol_prev > vol_mult * vol_ma_prev)

    out["ret"] = ret
    out["vol_ma"] = vol_ma
    out["is_capitulation_prev"] = is_capitulation_prev.fillna(False)
    out["capitulation_open"] = open_prev
    out["capitulation_low"] = low_prev
    out["capitulation_vol"] = vol_prev

    return out


def generate_signals(df, drop_pct, vol_mult, vol_n, hold_max):
    ind = indicators(df, drop_pct, vol_mult, vol_n, hold_max)

    ret = ind["ret"]
    vol = df["volume"]
    close = df["close"]
    open_ = df["open"]

    is_cap_prev = ind["is_capitulation_prev"]
    cap_vol_prev = ind["capitulation_vol"]
    cap_open_prev = ind["capitulation_open"]
    cap_low_prev = ind["capitulation_low"]

    # Current closed bar: lower tick volume than the capitulation bar (prev),
    # and close >= open (first non-bearish close), confirming exhaustion.
    exhaustion_now = (vol < cap_vol_prev) & (close >= open_)

    entry_signal = (is_cap_prev & exhaustion_now).fillna(False)

    # Entry on the open of the next bar -> shift signal forward by 1
    entries = entry_signal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    # Track the reference capitulation levels in effect at each bar (the
    # capitulation bar referenced by the entry that triggered at this index).
    # At the time entries[i] is True, the capitulation bar is i-2 (prev-of-prev
    # relative to signal bar i-1), so capitulation_open/low at signal bar i-1
    # (== cap_open_prev/cap_low_prev computed from bar i-2) describe it.
    cap_open_arr = cap_open_prev.to_numpy()
    cap_low_arr = cap_low_prev.to_numpy()
    close_arr = close.to_numpy()

    hold_max_i = int(hold_max)

    for i in entry_idx:
        # entries[i] True means signal computed at bar i-1 (using data up to
        # i-1, capitulation bar at i-2). The relevant capitulation open/low
        # values are those stored at index i-1.
        sig_bar = i - 1
        if sig_bar < 0:
            continue
        target_open = cap_open_arr[sig_bar]
        stop_low = cap_low_arr[sig_bar]
        if np.isnan(target_open) or np.isnan(stop_low):
            continue

        exit_idx = None
        last_bar = min(n - 1, i + hold_max_i)
        for j in range(i, last_bar + 1):
            c = close_arr[j]
            if c >= target_open:
                exit_idx = j
                break
            if c < stop_low:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = last_bar

        exits.iloc[exit_idx] = True

    return entries, exits