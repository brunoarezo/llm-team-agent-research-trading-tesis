import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "gap_k": (0.2, 2.0, "float"),
    "vol_k": (0.8, 2.5, "float"),
    "hold_bars": (1, 6, "int"),
    "bars_per_session": (5, 9, "int"),
}


def _session_id(n, bars_per_session):
    idx = np.arange(n)
    return idx // bars_per_session


def indicators(df, atr_n, gap_k, vol_k, hold_bars, bars_per_session):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]
    n = len(df)

    session = pd.Series(_session_id(n, bars_per_session), index=df.index)
    bar_in_session = pd.Series(np.arange(n), index=df.index) - session * bars_per_session

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    is_first_bar = bar_in_session == 0

    prev_session_close = close.where(bar_in_session == bars_per_session - 1)
    prev_session_close = prev_session_close.ffill().shift(1)

    gap = (open_ - prev_session_close) / atr

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    first_bar_volume = volume.where(is_first_bar)
    ffilled_first_vol = first_bar_volume.ffill()
    first_vol_series = first_bar_volume.dropna()
    median_first_vol = first_vol_series.rolling(20, min_periods=5).median().shift(1)
    median_first_vol_aligned = median_first_vol.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["session"] = session
    out["bar_in_session"] = bar_in_session
    out["atr"] = atr
    out["gap"] = gap
    out["close_pos"] = close_pos
    out["is_first_bar"] = is_first_bar.astype(float)
    out["first_bar_volume"] = ffilled_first_vol
    out["median_first_vol"] = median_first_vol_aligned
    return out


def generate_signals(df, atr_n, gap_k, vol_k, hold_bars, bars_per_session):
    ind = indicators(df, atr_n, gap_k, vol_k, hold_bars, bars_per_session)

    is_first_bar = ind["is_first_bar"] == 1.0
    gap_cond = ind["gap"] < -gap_k
    close_pos_cond = ind["close_pos"] < 0.3333
    vol_cond = ind["first_bar_volume"] > vol_k * ind["median_first_vol"]

    entries = is_first_bar & gap_cond & close_pos_cond & vol_cond
    entries = entries.fillna(False)

    n = len(df)
    close = df["close"]
    session = ind["session"].to_numpy()
    bar_in_session = ind["bar_in_session"].to_numpy()

    prev_session_close = close.where(ind["bar_in_session"] == bars_per_session - 1)
    prev_session_close = prev_session_close.ffill().shift(1)
    prev_close_arr = prev_session_close.to_numpy()

    close_arr = close.to_numpy()
    entries_arr = entries.to_numpy()

    exits = np.zeros(n, dtype=bool)
    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            last_bar_of_session = (
                i == n - 1 or bar_in_session[i] == bars_per_session - 1
            )
            reached_target = (
                not np.isnan(prev_close_arr[i]) and close_arr[i] >= prev_close_arr[i]
            )
            if bars_held >= hold_bars or last_bar_of_session or reached_target:
                exits[i] = True
                in_position = False
                entry_idx = -1

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i

    exits_series = pd.Series(exits, index=df.index)
    return entries, exits_series