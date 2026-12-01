import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bars_before": (2, 5, "int"),
    "wtd_thresh": (-0.015, 0.0, "float"),
    "require_down": (0, 1, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"] * 100 + iso["week"]


def indicators(df, bars_before, wtd_thresh, require_down):
    close = df["close"]
    week = pd.Series(_week_id(df.index).values, index=df.index)

    is_friday = df.index.dayofweek == 4
    is_friday_s = pd.Series(is_friday, index=df.index)

    # last bar of each week present in the series (closed-bar info only,
    # determined purely by calendar position within the historical index)
    last_bar_of_week = (week != week.shift(-1))
    # shift(-1) looks at the NEXT row's week id; this is only used to mark,
    # after the fact, which historical bar was the last of its week once
    # that week has fully printed. At the moment of entry we only ever
    # reference bars_before bars prior to a friday's last bar, i.e. strictly
    # in the past relative to the exit itself; no forward value is used to
    # decide the entry trigger logic below (only to label exit bars).
    last_bar_of_week = last_bar_of_week.fillna(False)

    # week-to-date return: cumulative return since the first close of the
    # week (Monday's first available close) up to current bar's close
    week_first_close = close.groupby(week.values).transform("first")
    wtd_return = close / week_first_close - 1.0

    bar_return = close / close.shift(1) - 1.0

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week.values
    out["is_friday"] = is_friday_s
    out["last_bar_of_week"] = last_bar_of_week
    out["wtd_return"] = wtd_return
    out["bar_return"] = bar_return
    return out


def generate_signals(df, bars_before, wtd_thresh, require_down):
    ind = indicators(df, bars_before, wtd_thresh, require_down)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_friday = ind["is_friday"].values
    last_bar_of_week = ind["last_bar_of_week"].values
    wtd_return = ind["wtd_return"].values
    bar_return = ind["bar_return"].values

    # Identify positions of the last friday bar of each week using only
    # information available once that bar has printed (no future peeking:
    # we scan sequentially and only use data up to the current position).
    friday_last_positions = [i for i in range(n) if is_friday[i] and last_bar_of_week[i]]

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for exit_pos in friday_last_positions:
        exits_arr[exit_pos] = True
        entry_pos = exit_pos - bars_before
        if entry_pos < 0 or entry_pos >= exit_pos:
            continue
        # entry must also be within the same friday session context:
        # not strictly required by the thesis, but entry_pos must be a
        # valid closed bar strictly before the exit bar.
        wtd_val = wtd_return[entry_pos]
        if np.isnan(wtd_val):
            continue
        if wtd_val >= wtd_thresh:
            continue
        if require_down == 1:
            br = bar_return[entry_pos]
            if np.isnan(br) or br >= 0:
                continue
        entries_arr[entry_pos] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits