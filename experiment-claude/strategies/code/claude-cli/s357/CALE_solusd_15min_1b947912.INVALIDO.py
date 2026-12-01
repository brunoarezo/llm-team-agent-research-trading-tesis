import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_bars": (1, 8, "int"),
    "range_q": (0.5, 1.5, "float"),
    "last_n": (4, 20, "int"),
    "trend_ma": (10, 100, "int"),
    "hold_bars": (1, 20, "int"),
}


def _weekend_range_and_monday_flags(df):
    idx = df.index
    dow = idx.dayofweek  # Monday=0 ... Sunday=6
    is_sat = dow == 5
    is_sun = dow == 6
    is_mon = dow == 0

    # weekend id: each weekend (sat+sun) belongs to the following Monday's date
    # compute the "next monday date" for each bar
    date = idx.normalize()
    days_to_add = (0 - dow) % 7
    days_to_add = np.where(days_to_add == 0, 7, days_to_add)
    next_monday = date + pd.to_timedelta(days_to_add, unit="D")
    # for Monday bars themselves, the relevant weekend is the immediately preceding one
    monday_date = np.where(is_mon, date, next_monday)

    s = pd.Series(1, index=idx)
    weekend_mask = is_sat | is_sun

    high_w = df["high"].where(weekend_mask)
    low_w = df["low"].where(weekend_mask)

    grp = pd.Series(monday_date, index=idx)

    weekend_high = high_w.groupby(grp).transform("max")
    weekend_low = low_w.groupby(grp).transform("min")

    return weekend_high, weekend_low, grp, is_mon, dow


def indicators(df, entry_bars, range_q, last_n, trend_ma, hold_bars):
    out = pd.DataFrame(index=df.index)

    weekend_high, weekend_low, grp, is_mon, dow = _weekend_range_and_monday_flags(df)

    # friday close: last close on Friday (dow==4) before the weekend, forward-filled
    is_fri = dow == 4
    fri_close_raw = df["close"].where(is_fri)
    fri_close = fri_close_raw.groupby(grp).transform(lambda x: x.ffill())
    # take the last known friday close within group (ffill handles within-group propagation)

    weekend_range = (weekend_high - weekend_low) / fri_close.replace(0, np.nan)

    # Only valid/finalized once weekend has fully closed, i.e. on/after Monday open.
    # Build a per-weekend-group single value, then forward fill only from Monday onward.
    # To avoid lookahead, we only reveal weekend_range starting at the first Monday bar of that group.
    first_mon_mask = is_mon
    # weekend_range computed from sat/sun bars only, so it is naturally known by Monday.
    # But we must ensure it's NaN before the weekend bars happen (not an issue for past weeks
    # since groupby uses closed historical weekend bars).

    # median of weekend_range over last_n previous weeks, evaluated once per weekend-group,
    # using only groups strictly before the current one.
    # Build one row per monday-group with its weekend_range value
    group_ids = grp
    # unique weekend_range per group (take first non-null, since constant within group on sat/sun rows,
    # but we need it attached at monday rows too for computing rolling median of past weeks)
    wr_by_group = weekend_range.groupby(group_ids).first()
    median_prev = wr_by_group.rolling(window=last_n, min_periods=1).median().shift(1)

    median_series = group_ids.map(median_prev)

    sma_trend = df["close"].rolling(window=trend_ma, min_periods=trend_ma).mean()

    # Sunday close per group (last close on Sunday), known by Monday
    is_sun = dow == 6
    sun_close_raw = df["close"].where(is_sun)
    sun_close_by_group = sun_close_raw.groupby(group_ids).transform(lambda x: x.ffill())

    out["weekend_range"] = weekend_range
    out["median_prev_range"] = median_series
    out["weekend_high"] = weekend_high
    out["weekend_low"] = weekend_low
    out["fri_close"] = fri_close
    out["sun_close"] = sun_close_by_group
    out["sma_trend"] = sma_trend
    out["is_monday"] = is_mon

    # bar count within monday session (1-indexed), to restrict entries to first entry_bars bars
    mon_bar_num = pd.Series(np.where(is_mon, 1, np.nan), index=df.index)
    mon_bar_num = mon_bar_num.groupby(group_ids).cumsum()
    out["monday_bar_num"] = mon_bar_num.where(is_mon)

    return out


def generate_signals(df, entry_bars, range_q, last_n, trend_ma, hold_bars):
    ind = indicators(df, entry_bars, range_q, last_n, trend_ma, hold_bars)

    compressed = ind["weekend_range"] < (range_q * ind["median_prev_range"])
    trend_ok = ind["sun_close"] > ind["sma_trend"]
    within_window = ind["is_monday"] & (ind["monday_bar_num"] <= entry_bars)

    valid = ind["median_prev_range"].notna() & ind["sma_trend"].notna() & ind["sun_close"].notna()

    entries = within_window & compressed & trend_ok & valid
    entries = entries.fillna(False)

    # Exit: hold_bars after entry, or close falls below weekend_low (propagate weekend_low
    # for the holding period using the entry's own weekend_low value)
    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    weekend_low_arr = ind["weekend_low"].to_numpy()
    close_arr = df["close"].to_numpy()

    for pos in entry_positions:
        wl = weekend_low_arr[pos]
        target = min(pos + hold_bars, n - 1)
        exit_pos = target
        for j in range(pos + 1, target + 1):
            if not np.isnan(wl) and close_arr[j] < wl:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits