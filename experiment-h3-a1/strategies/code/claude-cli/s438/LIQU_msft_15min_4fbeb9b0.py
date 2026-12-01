import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (10, 80, "int"),
    "gap_atr_mult": (0.3, 2.0, "float"),
    "hold_bars": (2, 40, "int"),
    "stop_atr_mult": (0.5, 3.0, "float"),
}


def _session_date(index):
    return index.normalize()


def _atr(df, atr_window):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()
    return atr


def indicators(df, atr_window, gap_atr_mult, hold_bars, stop_atr_mult):
    atr = _atr(df, atr_window)

    session = _session_date(df.index)
    is_first_bar = session != session.to_series(index=df.index).shift(1)
    is_first_bar = is_first_bar.fillna(True)

    prev_session_close = df["close"].where(is_first_bar.shift(-1).fillna(False) == False, np.nan)
    # Previous session's close = close of the bar right before the first bar of each session.
    prev_close_at_open = df["close"].shift(1)
    gap = df["open"] - prev_close_at_open
    gap_threshold = -gap_atr_mult * atr

    reclaim = df["close"] > df["open"]

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_first_bar"] = is_first_bar.astype(float)
    out["gap"] = gap
    out["gap_threshold"] = gap_threshold
    out["reclaim"] = reclaim.astype(float)
    return out


def generate_signals(df, atr_window, gap_atr_mult, hold_bars, stop_atr_mult):
    n = len(df)
    atr = _atr(df, atr_window)

    session = _session_date(df.index)
    session_series = session.to_series(index=df.index)
    is_first_bar = (session_series != session_series.shift(1)).fillna(True)

    prev_close_at_open = df["close"].shift(1)
    gap = df["open"] - prev_close_at_open
    gap_down_enough = gap <= (-gap_atr_mult * atr)
    reclaim = df["close"] > df["open"]

    valid_entry_bar = is_first_bar & gap_down_enough & reclaim & atr.notna() & prev_close_at_open.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    valid_entry_arr = valid_entry_bar.to_numpy()
    is_first_bar_arr = is_first_bar.to_numpy()
    atr_arr = atr.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    in_position = False
    entry_price = None
    stop_price = None
    bars_in_trade = 0

    while i < n:
        if not in_position:
            if valid_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close[i]
                stop_price = entry_price - stop_atr_mult * atr_arr[i]
                bars_in_trade = 0
            i += 1
            continue

        # in position: check for exit conditions on bars after entry
        bars_in_trade += 1
        is_last_of_session = (i + 1 >= n) or is_first_bar_arr[i + 1]
        hit_stop = low[i] <= stop_price
        time_exit = bars_in_trade >= hold_bars

        if hit_stop or time_exit or is_last_of_session:
            exits_arr[i] = True
            in_position = False
            entry_price = None
            stop_price = None
            bars_in_trade = 0

        i += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits