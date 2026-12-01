import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "pull_n": (5, 30, "int"),
    "pull_max": (0.005, 0.03, "float"),
    "comp_mult": (0.4, 1.2, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, ma_n, pull_n, pull_max, comp_mult, hold_bars):
    close = df["close"]
    volume = df["volume"]

    sma = close.rolling(ma_n).mean()
    sma_prev = sma.shift(ma_n)

    rolling_max_close = close.rolling(pull_n).max()
    pullback_pct = (rolling_max_close - close) / rolling_max_close

    vol_ma3 = volume.rolling(3).mean()
    vol_med50 = volume.rolling(50).median()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_prev"] = sma_prev
    out["rolling_max_close"] = rolling_max_close
    out["pullback_pct"] = pullback_pct
    out["vol_ma3"] = vol_ma3
    out["vol_med50"] = vol_med50
    return out


def generate_signals(df, ma_n, pull_n, pull_max, comp_mult, hold_bars):
    close = df["close"]
    ind = indicators(df, ma_n, pull_n, pull_max, comp_mult, hold_bars)

    cond_trend = (close > ind["sma"]) & (ind["sma"] > ind["sma_prev"])
    cond_pullback = (close < ind["rolling_max_close"]) & (ind["pullback_pct"] < pull_max)
    cond_compression = ind["vol_ma3"] < (comp_mult * ind["vol_med50"])

    setup = cond_trend & cond_pullback & cond_compression
    setup = setup.fillna(False)

    entries = setup.shift(1).fillna(False).astype(bool)

    is_regular_session = pd.Series(True, index=df.index)
    if isinstance(df.index, pd.DatetimeIndex):
        dates = df.index.normalize()
        last_bar_of_day = pd.Series(dates, index=df.index).ne(
            pd.Series(dates, index=df.index).shift(-1)
        )
        last_bar_of_day = last_bar_of_day.fillna(True)
    else:
        last_bar_of_day = pd.Series(False, index=df.index)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    rolling_max_at_entry_ref = ind["rolling_max_close"].shift(1).to_numpy()
    last_bar_arr = last_bar_of_day.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    open_entry_idx = -1
    entry_ref_max = np.nan

    for i in range(n):
        if open_entry_idx == -1 and entries_arr[i]:
            open_entry_idx = i
            entry_ref_max = rolling_max_at_entry_ref[i]
            continue

        if open_entry_idx != -1:
            bars_held = i - open_entry_idx
            hit_target = (not np.isnan(entry_ref_max)) and (close_arr[i] > entry_ref_max)
            hit_hold = bars_held >= hold_bars
            hit_session_end = last_bar_arr[i]

            if hit_target or hit_hold or hit_session_end:
                exits_arr[i] = True
                open_entry_idx = -1
                entry_ref_max = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits