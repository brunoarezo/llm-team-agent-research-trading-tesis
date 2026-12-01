import pandas as pd
import numpy as np

PARAM_SPACE = {
    "overnight_bars": (2, 8, "int"),
    "buffer_atr": (0.0, 1.2, "float"),
    "atr_len": (8, 140, "int"),
    "hold_bars": (1, 10, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _session_context(df):
    # Calendar-day sessions. The first bar of each day is the "apertura
    # europea". Bars within the same day are numbered 0,1,2,... to know how
    # many bars have elapsed since the session open.
    day = pd.Series(df.index.normalize(), index=df.index)
    bars_since_open = day.groupby(day).cumcount()
    is_session_start = bars_since_open == 0
    return day, bars_since_open, is_session_start


def indicators(df, overnight_bars, buffer_atr, atr_len, hold_bars, stop_atr):
    tr = _true_range(df)
    # ATR known strictly before the current bar opens: average true range of
    # the trailing window, then shifted one bar so nothing from the current
    # bar leaks into the value used to size the breakout threshold.
    atr = tr.rolling(atr_len, min_periods=atr_len).mean().shift(1)

    # Overnight range: the high/low of the last `overnight_bars` CLOSED bars
    # before the current bar. Computed continuously for every bar; it is only
    # meaningful/used at the first bars of a session, but no lookahead is
    # introduced by computing it everywhere (shift(1) before rolling).
    overnight_high = df["high"].shift(1).rolling(overnight_bars, min_periods=overnight_bars).max()
    overnight_low = df["low"].shift(1).rolling(overnight_bars, min_periods=overnight_bars).min()

    _, bars_since_open, is_session_start = _session_context(df)

    entry_threshold = overnight_high + buffer_atr * atr

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "overnight_high": overnight_high,
            "overnight_low": overnight_low,
            "entry_threshold": entry_threshold,
            "bars_since_open": bars_since_open,
            "is_session_start": is_session_start.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, overnight_bars, buffer_atr, atr_len, hold_bars, stop_atr):
    ind = indicators(df, overnight_bars, buffer_atr, atr_len, hold_bars, stop_atr)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    day, bars_since_open, _ = _session_context(df)

    close = df["close"].values
    low = df["low"].values
    threshold = ind["entry_threshold"].values
    atr_vals = ind["atr"].values
    bso = bars_since_open.values
    day_vals = day.values
    n = len(df)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_level = np.nan
    traded_today_key = None

    max_entry_bars = 3  # first 3 bars of the session are eligible for entry

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            day_changed = day_vals[i] != day_vals[entry_idx]
            hit_stop = low[i] < stop_level
            time_stop = bars_held >= hold_bars

            if hit_stop or time_stop or day_changed:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_level = np.nan
                # if the day changed we must not skip evaluating a fresh
                # entry on this same bar for the new day, so fall through
            else:
                continue

        if in_position:
            continue

        # eligible to look for a fresh entry only within the first bars of
        # the session, once per day
        if bso[i] >= max_entry_bars:
            continue
        if np.isnan(threshold[i]) or np.isnan(atr_vals[i]):
            continue

        today_key = day_vals[i]
        if traded_today_key == today_key:
            continue

        if close[i] > threshold[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close[i]
            stop_level = entry_price - stop_atr * atr_vals[i]
            traded_today_key = today_key

    return entries, exits