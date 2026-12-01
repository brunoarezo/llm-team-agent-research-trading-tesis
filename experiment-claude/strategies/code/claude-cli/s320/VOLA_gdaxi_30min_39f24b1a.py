import pandas as pd
import numpy as np

PARAM_SPACE = {
    "opening_bars": (2, 8, "int"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (0.8, 2.5, "float"),
    "hold_bars": (3, 20, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, opening_bars, atr_n, atr_mult, hold_bars):
    session = _session_id(df.index)

    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_num = session.groupby(session).cumcount() + 1
    is_opening = bar_num <= opening_bars

    high_open = df["high"].where(is_opening)
    low_open = df["low"].where(is_opening)

    or_high_running = high_open.groupby(session).cummax()
    or_low_running = low_open.groupby(session).cummin()

    or_high = or_high_running.groupby(session).ffill()
    or_low = or_low_running.groupby(session).ffill()

    or_ready = bar_num > opening_bars

    or_high = or_high.where(or_ready)
    or_low = or_low.where(or_ready)

    bar_range = df["high"] - df["low"]

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["opening_range_high"] = or_high
    out["opening_range_low"] = or_low
    out["bar_range"] = bar_range
    out["bar_num"] = bar_num
    out["is_range_ready"] = or_ready
    out["range_vs_atr"] = bar_range / atr
    return out


def generate_signals(df, opening_bars, atr_n, atr_mult, hold_bars):
    ind = indicators(df, opening_bars, atr_n, atr_mult, hold_bars)
    session = _session_id(df.index)

    or_high = ind["opening_range_high"]
    or_low = ind["opening_range_low"]
    ready = ind["is_range_ready"].fillna(False)

    breakout_up = (df["close"] > or_high) & (ind["bar_range"] > atr_mult * ind["atr"])
    entries = breakout_up & ready
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    session_vals = session.values
    close_vals = df["close"].values
    or_low_vals = or_low.values
    entries_vals = entries.values

    in_position = False
    entry_idx = -1
    entry_session = None

    for i in range(n):
        if in_position:
            bars_since = i - entry_idx
            cur_session = session_vals[i]
            session_changed = cur_session != entry_session
            below_low = (
                not np.isnan(or_low_vals[i])
                and close_vals[i] < or_low_vals[i]
            )
            time_exit = bars_since >= hold_bars
            if below_low or time_exit or session_changed:
                exits.iloc[i] = True
                in_position = False
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i
            entry_session = session_vals[i]

    return entries, exits