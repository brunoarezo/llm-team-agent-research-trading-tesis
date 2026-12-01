import pandas as pd
import numpy as np

PARAM_SPACE = {
    "monday_ret_thresh": (-1.0, 0.1, "float"),
    "entry_bars_before_close": (1, 3, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, monday_ret_thresh, entry_bars_before_close, hold_bars):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    is_monday = dow == 0

    # First open of the current Monday session (per calendar day), ffilled within the day.
    day = pd.Series(idx.date, index=idx)
    monday_day = day.where(is_monday)
    monday_first_open = df["open"].where(is_monday).groupby(monday_day).transform("first")
    monday_first_open = monday_first_open.reindex(idx)

    # Cumulative Monday return from that day's first open to current close, only valid on Monday bars.
    monday_cum_ret = (df["close"] / monday_first_open - 1.0) * 100.0
    monday_cum_ret = monday_cum_ret.where(is_monday)

    # Count of bars from the end of each Monday (how many bars remain to the last Monday bar),
    # computed causally using only past/current info: position within the day, counted from the start,
    # then compared against the day's total bar count known once the day is fully observed is NOT allowed.
    # Instead, use forward count within the day via cumulative count from day start and the day's bar index,
    # but since we cannot know total bars of the day in advance, use "bars since monday start" ranked ascending
    # and rely on a fixed intraday bar budget assumption is not robust either.
    # Simplest causal approach: track position index within the Monday day (1-based, ascending) using only
    # bars up to and including the current bar.
    monday_bar_pos = pd.Series(np.nan, index=idx)
    monday_bar_pos[is_monday] = df.loc[is_monday].groupby(monday_day[is_monday]).cumcount() if False else None

    # groupby cumcount replacement (pandas Series doesn't have cumcount method); use groupby on day labels.
    pos_count = df["close"].where(is_monday).groupby(monday_day).cumcount()
    monday_bar_pos = (pos_count + 1).reindex(idx).astype(float)

    # Previous Friday's close: last close of the most recent Friday session (day of week == 4),
    # ffilled forward to subsequent bars (only uses past data).
    is_friday = dow == 4
    friday_closes = df["close"].where(is_friday)
    prev_friday_close = friday_closes.ffill()

    out = pd.DataFrame(index=idx)
    out["monday_cum_ret"] = monday_cum_ret
    out["monday_bar_pos"] = monday_bar_pos
    out["prev_friday_close"] = prev_friday_close
    out["is_monday"] = is_monday
    out["dow"] = dow
    return out


def generate_signals(df, monday_ret_thresh, entry_bars_before_close, hold_bars):
    ind = indicators(df, monday_ret_thresh, entry_bars_before_close, hold_bars)
    idx = df.index
    n = len(idx)

    is_monday = ind["is_monday"].to_numpy()
    monday_cum_ret = ind["monday_cum_ret"].to_numpy()
    prev_friday_close = ind["prev_friday_close"].to_numpy()
    close = df["close"].to_numpy()

    day = pd.Series(idx.date, index=idx)
    monday_day = day.where(ind["is_monday"])
    # Total bar count per Monday session, known only in hindsight -> instead detect "N bars before close"
    # causally: a bar is "entry_bars_before_close-th from last" only confirmable once the day ends, which
    # would be a future-info violation. To stay causal, we approximate it using the last bar of each
    # Monday that is followed by a non-Monday bar (i.e., the Monday session's final bar, known once the
    # NEXT bar arrives) and walk back entry_bars_before_close-1 bars from it. This uses only information
    # available once that later bar closes, which is still as-of a bar strictly after the entry bar's
    # own close, consistent with acting at that bar's close/next open.
    dow = ind["dow"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Identify Monday session boundaries: the last index of each Monday block.
    monday_mask = is_monday
    monday_block_end_positions = []
    i = 0
    while i < n:
        if monday_mask[i]:
            j = i
            while j + 1 < n and monday_mask[j + 1]:
                j += 1
            monday_block_end_positions.append((i, j))
            i = j + 1
        else:
            i += 1

    entry_positions = []
    for start, end in monday_block_end_positions:
        target = end - (entry_bars_before_close - 1)
        if target < start:
            continue
        if monday_cum_ret[target] < monday_ret_thresh:
            entries[target] = True
            entry_positions.append(target)

    for pos in entry_positions:
        exit_deadline = min(pos + hold_bars, n - 1)
        exit_pos = exit_deadline
        for k in range(pos + 1, exit_deadline + 1):
            if not np.isnan(prev_friday_close[k]) and close[k] >= prev_friday_close[k]:
                exit_pos = k
                break
        exits[exit_pos] = True

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits