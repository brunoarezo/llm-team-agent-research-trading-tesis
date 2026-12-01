import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_bars_before_close": (1, 6, "int"),
    "wtd_threshold": (-0.05, 0.02, "float"),
}


def _session_structure(df):
    """Calendar/session bookkeeping shared by indicators() and generate_signals().

    All of this depends only on the exchange calendar (which day is a
    Friday, how many bars a session has, which bar is the last bar of the
    day) -- never on future price data.
    """
    idx = df.index
    date = pd.Series(idx.normalize(), index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)
    is_friday = dow == 4

    day_size = date.groupby(date).transform("size")
    day_cumcount = date.groupby(date).cumcount()
    # bars_from_end == 0 on the last bar of the session, 1 on the
    # second-to-last bar, etc.
    bars_from_end = (day_size - 1 - day_cumcount).astype(int)

    return date, is_friday, bars_from_end


def _weekly_return(df, date, is_friday):
    """Return-to-date of the current week, measured with only closed bars.

    anchor = close of the last bar of the PREVIOUS Friday's session.
    last_closed = close of the bar immediately before the current one
    (the current bar's own aggregate is never used).
    """
    close = df["close"]

    last_close_per_day = close.groupby(date).transform("last")
    # one row per calendar day, last close of that day
    day_last_close = close.groupby(date).last()

    friday_dates = pd.Series(day_last_close.index)
    friday_dates = friday_dates[friday_dates.map(lambda d: d.dayofweek) == 4]
    friday_closes = day_last_close.loc[friday_dates]
    # the close of the previous Friday's session, aligned to each Friday date
    prev_friday_close = friday_closes.shift(1)

    anchor = date.map(prev_friday_close)
    last_closed_before_entry = close.shift(1)

    wtd_return = last_closed_before_entry / anchor - 1.0
    wtd_return = wtd_return.where(is_friday)
    return wtd_return, last_closed_before_entry, anchor, last_close_per_day


def indicators(df, entry_bars_before_close, wtd_threshold):
    date, is_friday, bars_from_end = _session_structure(df)
    wtd_return, last_closed_before_entry, anchor, last_close_per_day = _weekly_return(
        df, date, is_friday
    )

    out = pd.DataFrame(index=df.index)
    out["is_friday"] = is_friday.astype(int)
    out["bars_from_end"] = bars_from_end
    out["day_last_close"] = last_close_per_day
    out["anchor_prev_friday_close"] = anchor
    out["last_closed_before_entry"] = last_closed_before_entry
    out["wtd_return"] = wtd_return
    out["entry_bars_before_close"] = entry_bars_before_close
    out["wtd_threshold"] = wtd_threshold
    return out


def generate_signals(df, entry_bars_before_close, wtd_threshold):
    date, is_friday, bars_from_end = _session_structure(df)
    wtd_return, _, _, _ = _weekly_return(df, date, is_friday)

    entries = (
        is_friday
        & (bars_from_end == entry_bars_before_close)
        & (wtd_return <= wtd_threshold)
    ).fillna(False)

    exits = (is_friday & (bars_from_end == 0)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits