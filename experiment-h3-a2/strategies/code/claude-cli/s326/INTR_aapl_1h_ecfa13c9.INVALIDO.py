import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tramo_final": (2, 6, "int"),
    "n": (10, 60, "int"),
    "k": (0.5, 3.0, "float"),
    "m": (0.4, 1.2, "float"),
}


def indicators(df, tramo_final, n, k, m):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(n, min_periods=n).std()
    vol_mean = volume.rolling(n, min_periods=n).mean()

    session_id = df.index.normalize()
    bar_pos = session_id.to_series(index=df.index).groupby(session_id).cumcount()
    session_size = bar_pos.groupby(session_id).transform("count")
    bars_from_end = (session_size - 1 - bar_pos)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["vol_mean"] = vol_mean
    out["bars_from_end"] = bars_from_end
    out["session_size"] = session_size
    out["threshold_down"] = -k * ret_std
    out["vol_threshold"] = m * vol_mean
    return out


def generate_signals(df, tramo_final, n, k, m):
    ind = indicators(df, tramo_final, n, k, m)
    close = df["close"]
    volume = df["volume"]

    in_final_stretch = ind["bars_from_end"] < tramo_final

    crash_bar = ind["ret"] < ind["threshold_down"]
    compressed_activity = volume < ind["vol_threshold"]

    entries = (in_final_stretch & crash_bar & compressed_activity).fillna(False)

    session_id = df.index.normalize()
    is_last_bar_of_session = ind["bars_from_end"] == 0

    prev_close_before_entry = close.shift(1).where(entries).groupby(session_id).ffill()
    recovered = close > prev_close_before_entry

    exit_signal = (is_last_bar_of_session | recovered.fillna(False))

    in_position = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    position_open = False
    entry_ref_close = np.nan

    entries_arr = entries.values
    close_arr = close.values
    last_bar_arr = is_last_bar_of_session.values
    prev_close_arr = close.shift(1).values

    exits_list = [False] * len(df)
    for i in range(len(df)):
        if position_open:
            if close_arr[i] > entry_ref_close or last_bar_arr[i]:
                exits_list[i] = True
                position_open = False
        if not position_open and entries_arr[i]:
            position_open = True
            entry_ref_close = prev_close_arr[i]
            if last_bar_arr[i]:
                exits_list[i] = True
                position_open = False

    exits = pd.Series(exits_list, index=df.index)

    return entries, exits