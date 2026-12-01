import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.005, 0.04, "float"),
    "range_mult": (0.5, 2.5, "float"),
    "atr_period": (5, 30, "int"),
    "stop_buffer": (0.0, 0.02, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, gap_min, range_mult, atr_period, stop_buffer):
    session = _session_id(df.index)
    is_first_bar = session != session.shift(1)

    prev_session_close = df["close"].where(is_first_bar.shift(1).fillna(False).infer_objects(copy=False))
    # more robust: last close of previous session = close right before the first bar of new session
    prev_close_at_first_bar = df["close"].shift(1).where(is_first_bar)
    prev_close_at_first_bar = prev_close_at_first_bar.ffill().where(is_first_bar)

    gap = (df["open"] / df["close"].shift(1)) - 1.0
    gap_at_open = gap.where(is_first_bar)

    bar_range = df["high"] - df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    first_bar_not_confirm = (df["close"] > df["open"]).where(is_first_bar)
    range_ratio = bar_range / atr

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar
    out["gap"] = gap_at_open
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["first_bar_bullish"] = first_bar_not_confirm
    out["first_bar_low"] = df["low"].where(is_first_bar)
    return out


def generate_signals(df, gap_min, range_mult, atr_period, stop_buffer):
    ind = indicators(df, gap_min, range_mult, atr_period, stop_buffer)
    session = _session_id(df.index)
    is_first_bar = ind["is_first_bar"]

    gap_signal = ind["gap"] < -gap_min
    absorption_signal = ind["range_ratio"] > range_mult
    reversal_signal = ind["first_bar_bullish"].fillna(False)

    entry_on_first_bar = (
        is_first_bar
        & gap_signal.fillna(False)
        & reversal_signal
        & absorption_signal.fillna(False)
    )

    entries = entry_on_first_bar.copy()
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_session = None
    stop_level = np.nan

    session_vals = session.values
    open_vals = df["open"].values
    high_vals = df["high"].values
    low_vals = df["low"].values
    close_vals = df["close"].values
    entries_vals = entries.values
    first_bar_vals = is_first_bar.values
    first_bar_low_vals = ind["first_bar_low"].values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        cur_session = session_vals[i]

        if in_position and cur_session != entry_session:
            # session already ended before this bar -> should have exited previously
            in_position = False

        if in_position:
            # structural stop: low breaches first bar's low
            if low_vals[i] < stop_level:
                exits_arr[i] = True
                in_position = False
            else:
                # check if this is the last bar of the session (next bar starts new session or end of data)
                is_last_bar_of_session = (i == n - 1) or (session_vals[i + 1] != cur_session)
                if is_last_bar_of_session:
                    exits_arr[i] = True
                    in_position = False

        if not in_position and entries_vals[i]:
            in_position = True
            entry_session = cur_session
            fb_low = first_bar_low_vals[i]
            stop_level = fb_low * (1.0 - stop_buffer)
            # if this entry bar itself is the last bar of the session, exit immediately at same bar close is not meaningful;
            # but keep simple: exit logic handled on subsequent bars/this same bar check below
            is_last_bar_of_session = (i == n - 1) or (session_vals[i + 1] != cur_session)
            if is_last_bar_of_session:
                exits_arr[i] = True
                in_position = False

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits