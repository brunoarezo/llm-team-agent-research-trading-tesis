import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.3, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "session_gap_hours": (3, 12, "int"),
}


def _session_first_bar_mask(df, session_gap_hours):
    idx = pd.Series(df.index, index=df.index)
    delta_hours = idx.diff().dt.total_seconds() / 3600.0
    is_first = delta_hours > session_gap_hours
    if len(is_first) > 0:
        is_first.iloc[0] = True
    return is_first


def indicators(df, atr_n, k, hold_bars, stop_atr, session_gap_hours):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    is_first_bar = _session_first_bar_mask(df, session_gap_hours)

    prev_session_close = pd.Series(np.nan, index=df.index)
    last_prev_close = np.nan
    for ts in df.index:
        prev_session_close.loc[ts] = last_prev_close
        if is_first_bar.loc[ts]:
            last_prev_close = prev_close.loc[ts]

    gap = open_ - prev_session_close
    recorrido_primera = close - open_
    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["is_first_bar"] = is_first_bar
    out["prev_session_close"] = prev_session_close
    out["gap"] = gap
    out["recorrido_primera"] = recorrido_primera
    out["close_pos_in_range"] = close_pos_in_range
    out["first_bar_low"] = low
    out["first_bar_high"] = high
    return out


def generate_signals(df, atr_n, k, hold_bars, stop_atr, session_gap_hours):
    ind = indicators(df, atr_n, k, hold_bars, stop_atr, session_gap_hours)
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_first_bar = ind["is_first_bar"].values
    gap = ind["gap"].values
    recorrido = ind["recorrido_primera"].values
    close_pos = ind["close_pos_in_range"].values
    atr_prev = ind["atr_prev"].values
    prev_session_close = ind["prev_session_close"].values
    first_low = ind["first_bar_low"].values
    close_arr = df["close"].values
    low_arr = df["low"].values

    in_position = False
    bars_held = 0
    stop_level = np.nan
    target_level = np.nan

    for i in range(n):
        if is_first_bar[i]:
            bars_held = 0

        if in_position:
            bars_held += 1
            hit_target = close_arr[i] >= target_level
            hit_stop = low_arr[i] <= stop_level
            time_exit = bars_held >= hold_bars
            if hit_target or hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
            continue

        if is_first_bar[i]:
            continue

        prev_is_first = is_first_bar[i - 1] if i > 0 else False
        if not prev_is_first:
            continue

        setup_ok = (
            gap[i - 1] < 0
            and not np.isnan(atr_prev[i - 1])
            and recorrido[i - 1] < -k * atr_prev[i - 1]
            and not np.isnan(close_pos[i - 1])
            and close_pos[i - 1] < (1.0 / 3.0)
        )

        if setup_ok:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            stop_level = first_low[i - 1] - stop_atr * atr_prev[i - 1]
            target_level = prev_session_close[i - 1]

    return entries, exits