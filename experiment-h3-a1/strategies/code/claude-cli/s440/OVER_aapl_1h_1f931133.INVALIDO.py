import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pos_max": (0.1, 0.6, "float"),
    "day_ret_max": (-0.03, 0.01, "float"),
    "hold_bars": (1, 5, "int"),
}


def _session_day(index):
    return pd.Series(index.date, index=index)


def indicators(df, close_pos_max, day_ret_max, hold_bars):
    day = _session_day(df.index)

    day_high = df.groupby(day)["high"].cummax()
    day_low = df.groupby(day)["low"].cummin()

    rng = (day_high - day_low).replace(0.0, np.nan)
    cpos = (df["close"] - day_low) / rng

    day_close = df.groupby(day)["close"].transform("last")
    is_last_bar = day.values != np.roll(day.values, -1)
    is_last_bar[-1] = True

    session_close = pd.Series(np.where(is_last_bar, df["close"], np.nan), index=df.index)
    session_close_ffill = session_close.ffill()
    prev_session_close = session_close_ffill.shift(1)

    day_ret = (df["close"] / prev_session_close) - 1.0

    out = pd.DataFrame(index=df.index)
    out["cpos"] = cpos
    out["day_ret"] = day_ret
    out["is_last_bar"] = is_last_bar
    out["day_close"] = day_close
    return out


def generate_signals(df, close_pos_max, day_ret_max, hold_bars):
    ind = indicators(df, close_pos_max, day_ret_max, hold_bars)

    entries = (
        ind["is_last_bar"]
        & (ind["cpos"] <= close_pos_max)
        & (ind["day_ret"] <= day_ret_max)
    ).fillna(False)

    entries_idx = np.flatnonzero(entries.values)
    exit_mask = np.zeros(len(df), dtype=bool)

    n = len(df)
    for i in entries_idx:
        exit_pos = i + hold_bars
        if exit_pos < n:
            exit_mask[exit_pos] = True

    exits = pd.Series(exit_mask, index=df.index)

    return entries, exits