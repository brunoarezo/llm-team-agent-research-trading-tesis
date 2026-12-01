import pandas as pd
import numpy as np

PARAM_SPACE = {
    "cierre_q": (0.10, 0.50, "float"),
    "k_sigma": (0.5, 3.0, "float"),
    "vol_window": (10, 60, "int"),
    "dia_max": (0.5, 3.0, "float"),
    "hold_max": (1, 5, "int"),
}


def _session_keys(df):
    """Clock-time based session markers, derived ONLY from each bar's own
    timestamp (no peeking at neighboring rows), so nothing here can leak
    future information. Assumes standard 1h bars labeled by bar start time
    for a 9:30-16:00 regular session (bars at 9,10,11,12,13,14,15h)."""
    hour = pd.Series(df.index.hour, index=df.index)
    date_key = pd.Series(df.index.normalize(), index=df.index)
    is_first_bar = hour == hour.min()  # placeholder, overwritten below
    return hour, date_key


def indicators(df, cierre_q, k_sigma, vol_window, dia_max, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    hour = pd.Series(df.index.hour, index=df.index)
    date_key = pd.Series(df.index.normalize(), index=df.index)

    # Fixed clock-time rule: whether THIS bar's own timestamp corresponds to
    # the first or the last regular-hour bar of its session. This depends
    # only on the bar's own label, never on whether later bars exist, so it
    # cannot use future data.
    is_first_bar = (hour == 9).astype(float)
    is_last_bar = (hour == 15).astype(float)

    ret = close.pct_change()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    vol_std = ret.rolling(vol_window, min_periods=vol_window).std()

    # Session-open and "previous bar close" computed only from the current
    # or earlier rows of the SAME calendar day (grouped), never from rows
    # that occur later in time than the row being evaluated.
    grp = date_key
    session_open = open_.groupby(grp).transform("first")
    prev_close_same_session = close.groupby(grp).shift(1)

    day_ret = (prev_close_same_session - session_open) / session_open

    out = pd.DataFrame(
        {
            "ret": ret,
            "close_pos": close_pos,
            "vol_std": vol_std,
            "day_ret": day_ret,
            "is_first_bar": is_first_bar,
            "is_last_bar": is_last_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, cierre_q, k_sigma, vol_window, dia_max, hold_max):
    ind = indicators(df, cierre_q, k_sigma, vol_window, dia_max, hold_max)

    ret = ind["ret"]
    close_pos = ind["close_pos"]
    vol_std = ind["vol_std"]
    day_ret = ind["day_ret"]
    is_first_bar = ind["is_first_bar"] > 0.5
    is_last_bar = ind["is_last_bar"] > 0.5

    cond_down = ret < 0
    cond_close_weak = close_pos < cierre_q
    cond_material_drop = ret < (-k_sigma * vol_std)
    cond_not_trend_day = day_ret > (-dia_max * vol_std)

    entries = (
        is_last_bar
        & cond_down
        & cond_close_weak
        & cond_material_drop
        & cond_not_trend_day
    ).fillna(False)

    # Normal exit: close of the first regular-session bar of the next
    # session. This flag is purely a function of each bar's own timestamp,
    # so it is known the instant that bar closes -- no lookahead.
    exit_normal = is_first_bar

    # Forced exit safety net: if hold_max bars elapse since an entry without
    # a "first bar of next session" having appeared, force the exit. This is
    # computed strictly from past entries (ffill of past entry positions),
    # never from future rows.
    n = len(df)
    idx_arr = np.arange(n)
    entry_vals = entries.values
    last_entry_pos = pd.Series(
        np.where(entry_vals, idx_arr, np.nan), index=df.index
    ).ffill()
    bars_since_entry = idx_arr - last_entry_pos.values
    had_entry = ~np.isnan(last_entry_pos.values)
    forced_exit = pd.Series(
        had_entry & (bars_since_entry == hold_max), index=df.index
    )

    exits = (exit_normal | forced_exit).fillna(False)

    # Never exit on the same bar an entry is generated.
    exits = exits & ~entries

    return entries.astype(bool), exits.astype(bool)