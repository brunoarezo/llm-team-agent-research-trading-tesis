import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (17, 22, "int"),
    "ret_window_bars": (1, 3, "int"),
    "thr_atr": (0.0, 1.0, "float"),
    "hold_bars": (1, 3, "int"),
}


def _session_open_true_range(df):
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    return tr


def _atr_pct(df, period=20):
    close = df["close"].to_numpy(dtype=float)
    tr = _session_open_true_range(df)
    tr_series = pd.Series(tr, index=df.index)
    atr = tr_series.rolling(window=period, min_periods=period).mean()
    atr_pct = (atr.to_numpy() / close) * 100.0
    return atr_pct


def _session_open_mask(df):
    hours = df.index.hour
    is_new_day = np.concatenate([[True], df.index.date[1:] != df.index.date[:-1]])
    # Approx: session open = first bar of each calendar day present in data
    return is_new_day


def _compute_core(df, entry_hour, ret_window_bars):
    close = df["close"].to_numpy(dtype=float)
    n = len(df)

    open_day_idx = np.full(n, -1, dtype=int)
    is_open = _session_open_mask(df)
    cur_open = -1
    for i in range(n):
        if is_open[i]:
            cur_open = i
        open_day_idx[i] = cur_open

    open_ret_window_close = np.full(n, np.nan)
    for i in range(n):
        base = open_day_idx[i]
        target = base + ret_window_bars
        if base >= 0 and target <= i and target < n:
            open_ret_window_close[i] = close[target]

    open_close = np.full(n, np.nan)
    for i in range(n):
        base = open_day_idx[i]
        if base >= 0 and base <= i:
            open_close[i] = close[base]

    morning_ret = np.where(
        (~np.isnan(open_ret_window_close)) & (~np.isnan(open_close)) & (open_close != 0),
        (open_ret_window_close - open_close) / open_close * 100.0,
        np.nan,
    )

    is_entry_hour = (df.index.hour == entry_hour)

    return morning_ret, is_entry_hour, open_day_idx


def indicators(df, entry_hour, ret_window_bars, thr_atr, hold_bars):
    morning_ret, is_entry_hour, open_day_idx = _compute_core(df, entry_hour, ret_window_bars)
    atr_pct = _atr_pct(df, period=20)

    out = pd.DataFrame(index=df.index)
    out["morning_ret_pct"] = morning_ret
    out["atr_pct"] = atr_pct
    out["thr_level"] = thr_atr * atr_pct
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["open_day_idx"] = open_day_idx.astype(float)
    return out


def generate_signals(df, entry_hour, ret_window_bars, thr_atr, hold_bars):
    n = len(df)
    morning_ret, is_entry_hour, open_day_idx = _compute_core(df, entry_hour, ret_window_bars)
    atr_pct = _atr_pct(df, period=20)

    thr_level = thr_atr * atr_pct

    valid = (~np.isnan(morning_ret)) & (~np.isnan(thr_level))
    cond = valid & (morning_ret > 0) & (morning_ret > thr_level) & is_entry_hour

    entries = pd.Series(cond, index=df.index).fillna(False)

    exit_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exit_arr[exit_pos] = True
        else:
            exit_arr[n - 1] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits