import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_days": (1, 5, "int"),
    "gap_atr_min": (0.0, 0.5, "float"),
    "hold_bars": (1, 5, "int"),
    "atr_len": (10, 30, "int"),
}


def _session_day(index):
    return pd.Series(index.date, index=index)


def _daily_prev_high(df, range_days):
    day = _session_day(df.index)
    daily_high = df["high"].groupby(day).max()
    daily_high.index = pd.to_datetime(daily_high.index)
    prev_high_daily = daily_high.rolling(range_days, min_periods=range_days).max().shift(1)
    day_dt = pd.to_datetime(day.values)
    prev_high = pd.Series(
        prev_high_daily.reindex(day_dt).values, index=df.index
    )
    return prev_high


def _prev_bar_gap(df):
    day = _session_day(df.index)
    is_first_of_day = day.values != np.roll(day.values, 1)
    is_first_of_day[0] = True

    open_ = df["open"].values
    close_ = df["close"].values
    prev_close = np.roll(close_, 1)
    prev_close[0] = np.nan

    gap = open_ - prev_close
    gap = pd.Series(gap, index=df.index)
    gap[~is_first_of_day] = np.nan
    return gap, pd.Series(is_first_of_day, index=df.index)


def indicators(df, range_days, gap_atr_min, hold_bars, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close_bar = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close_bar).abs(),
            (low - prev_close_bar).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    prev_high = _daily_prev_high(df, range_days)
    gap, is_first_of_day = _prev_bar_gap(df)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_high"] = prev_high
    out["gap"] = gap
    out["is_first_of_day"] = is_first_of_day
    out["gap_in_atr"] = gap / atr
    out["close_minus_prev_high"] = close - prev_high
    return out


def generate_signals(df, range_days, gap_atr_min, hold_bars, atr_len):
    ind = indicators(df, range_days, gap_atr_min, hold_bars, atr_len)
    n = len(df)

    close = df["close"]
    low = df["low"]

    is_first_of_day = ind["is_first_of_day"].fillna(False).astype(bool)
    valid = ind["prev_high"].notna() & ind["atr"].notna() & ind["gap"].notna()

    accepted_gap = (
        is_first_of_day
        & valid
        & (close > ind["prev_high"])
        & (ind["gap"] >= gap_atr_min * ind["atr"])
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    low_vals = low.values
    signal_idx = np.flatnonzero(accepted_gap.values)

    open_positions_until = -1

    for sig_i in signal_idx:
        entry_i = sig_i + 1
        if entry_i >= n:
            continue
        # Avoid overlapping entries: only take signal if not already in a position
        if entry_i <= open_positions_until:
            continue

        entries[entry_i] = True
        entry_low = low_vals[entry_i]

        planned_exit_i = min(entry_i + hold_bars, n - 1)
        exit_i = planned_exit_i

        # Early exit: first bar after entry (inclusive) where close < entry bar's low
        for j in range(entry_i, planned_exit_i + 1):
            if j == entry_i:
                continue
            if close_vals[j] < entry_low:
                exit_i = j
                break

        exits[exit_i] = True
        open_positions_until = exit_i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits