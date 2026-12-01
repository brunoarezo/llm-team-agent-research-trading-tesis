import numpy as np
import pandas as pd

PARAM_SPACE = {
    "spike_sigma": (1.5, 4.0, "float"),
    "vol_len": (24, 240, "int"),
    "recover_frac": (0.2, 0.9, "float"),
    "max_hold": (2, 24, "int"),
    "veto_drop": (0.005, 0.06, "float"),
}


def indicators(df, spike_sigma, vol_len, recover_frac, max_hold, veto_drop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    bar_return = close.pct_change()
    vol = bar_return.rolling(vol_len).std()

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    veto_len = vol_len
    ref_close = close.shift(veto_len)
    veto_level = ref_close * (1 - veto_drop)

    z_score = bar_return / vol

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["vol"] = vol
    out["z_score"] = z_score
    out["close_pos_in_range"] = close_pos_in_range
    out["ref_close"] = ref_close
    out["veto_level"] = veto_level
    out["bar_range"] = bar_range
    out["high"] = high
    out["low"] = low
    out["close"] = close
    out["open"] = open_
    return out


def generate_signals(df, spike_sigma, vol_len, recover_frac, max_hold, veto_drop):
    ind = indicators(df, spike_sigma, vol_len, recover_frac, max_hold, veto_drop)

    spike_condition = ind["z_score"] < -spike_sigma
    capitulation_condition = ind["close_pos_in_range"] < (1.0 / 3.0)
    veto_condition = ind["close"] > ind["veto_level"]

    valid = ind["vol"].notna() & ind["bar_range"].notna() & ind["ref_close"].notna()

    entry_signal = spike_condition & capitulation_condition & veto_condition & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = ind["close"].to_numpy()
    high_vals = ind["high"].to_numpy()
    low_vals = ind["low"].to_numpy()
    entry_signal_vals = entry_signal.to_numpy()

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    target_price = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = close_vals[i] >= target_price
            timed_out = bars_held >= max_hold
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
                target_price = np.nan
                continue

        if (not in_position) and entry_signal_vals[i]:
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            entry_close = close_vals[i]
            impulse_high = high_vals[i]
            target_price = entry_close + recover_frac * (impulse_high - entry_close)

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits