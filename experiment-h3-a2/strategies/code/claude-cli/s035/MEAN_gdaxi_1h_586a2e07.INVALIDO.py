import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_k": (0.5, 3.0, "float"),
    "gap_win": (10, 60, "int"),
    "hold_bars": (2, 10, "int"),
    "up_atr": (0.5, 3.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=n, min_periods=n).mean()


def indicators(df, gap_k, gap_win, hold_bars, up_atr, stop_atr):
    idx = df.index
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    if isinstance(idx, pd.DatetimeIndex):
        session = pd.Series(idx.date, index=idx)
    else:
        session = pd.Series(idx.values, index=idx)
    first_bar = session.ne(session.shift(1))
    first_bar.iloc[0] = True

    prev_close = close.shift(1)
    raw_gap = open_ / prev_close - 1

    gap_first = raw_gap.where(first_bar)
    gap_first_valid = gap_first.dropna()
    gap_std_valid = gap_first_valid.rolling(
        window=int(gap_win), min_periods=int(gap_win)
    ).std().shift(1)
    gap_norm_valid = gap_first_valid / gap_std_valid

    gap_norm = pd.Series(np.nan, index=idx)
    gap_norm.loc[gap_norm_valid.index] = gap_norm_valid

    bar_range = high - low
    range_first = bar_range.where(first_bar)
    range_first_valid = range_first.dropna()
    range_med_valid = range_first_valid.rolling(
        window=20, min_periods=20
    ).median().shift(1)

    range_median20 = pd.Series(np.nan, index=idx)
    range_median20.loc[range_med_valid.index] = range_med_valid

    atr14 = _atr(df, 14)

    out = pd.DataFrame(
        {
            "gap_norm": gap_norm,
            "atr14": atr14,
            "bar_range": bar_range,
            "range_median20": range_median20,
            "first_bar": first_bar.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, gap_k, gap_win, hold_bars, up_atr, stop_atr):
    ind = indicators(df, gap_k, gap_win, hold_bars, up_atr, stop_atr)

    first_bar = ind["first_bar"] > 0.5
    cond = (
        first_bar
        & (ind["gap_norm"] <= -gap_k)
        & (df["close"] > df["open"])
        & (ind["bar_range"] > ind["range_median20"])
        & ind["atr14"].notna()
    )
    cond = cond.fillna(False)

    n = len(df)
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    atr_arr = ind["atr14"].to_numpy(dtype=float)
    cond_arr = cond.to_numpy(dtype=bool)

    if isinstance(df.index, pd.DatetimeIndex):
        hours = df.index.hour.to_numpy()
    else:
        hours = np.full(n, -1)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    eod_hour = 17
    max_session_bars = 12
    hold_bars_i = int(round(hold_bars))

    in_pos = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_pos:
            bars_since_entry += 1
            stop_price = entry_price - stop_atr * entry_atr
            target_price = entry_price + up_atr * entry_atr
            hit_stop = low[i] <= stop_price
            hit_target = high[i] >= target_price
            time_exit = bars_since_entry >= hold_bars_i
            session_end = (hours[i] >= eod_hour) or (bars_since_entry >= max_session_bars)
            if hit_stop or hit_target or time_exit or session_end:
                exits[i] = True
                in_pos = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_since_entry = 0
                continue
        if (not in_pos) and cond_arr[i]:
            entries[i] = True
            in_pos = True
            entry_price = close[i]
            entry_atr = atr_arr[i]
            bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s