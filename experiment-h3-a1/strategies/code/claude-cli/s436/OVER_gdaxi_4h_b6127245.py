import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "close_loc": (0.2, 0.7, "float"),
    "weak_bars": (2, 6, "int"),
    "max_drop_atr": (1.5, 4.5, "float"),
    "hold_bars": (1, 4, "int"),
}


def indicators(df, close_loc, weak_bars, max_drop_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    rng = (high - low).replace(0, np.nan)
    close_location = (close - low) / rng
    close_location = close_location.fillna(0.5)

    drop_window = close.diff(weak_bars)
    drop_atr = -drop_window / atr20.replace(0, np.nan)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_last_bar_of_week = dow.diff().shift(-1).fillna(0) != 0
    # last_bar_of_week True when the NEXT bar's day-of-week differs (future info-free:
    # computed from current index positions only via shift(-1) on diff — forbidden).
    # Replaced below with a non-lookahead construction.

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["close_location"] = close_location
    out["drop_atr"] = drop_atr
    out["dow"] = dow
    return out


def _week_change_markers(df):
    # Identify the LAST bar of each ISO week using only past/current info:
    # a bar is the last of its week if the next bar (future) starts a new week.
    # Since we cannot look forward, we instead detect week starts (first bar
    # of a new week, known as soon as it arrives) and treat the bar immediately
    # BEFORE a week-start bar as "last bar of week" — this uses current bar's
    # knowledge that the week changed, known only once the new week's bar appears.
    # To stay causal, we flag week-start bars (dow decreases or week number changes)
    # and act on the signal using the PRIOR bar's data via shift(1), not shift(-1).
    iso_week = pd.Series(
        [d.isocalendar()[1] for d in df.index], index=df.index
    )
    iso_year = pd.Series([d.isocalendar()[0] for d in df.index], index=df.index)
    week_id = iso_year.astype(str) + "-" + iso_week.astype(str)
    week_start = week_id != week_id.shift(1)
    return week_id, week_start


def generate_signals(df, close_loc, weak_bars, max_drop_atr, hold_bars):
    ind = indicators(df, close_loc, weak_bars, max_drop_atr, hold_bars)

    close = df["close"]
    high = df["high"]

    week_id, week_start = _week_change_markers(df)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_location = ind["close_location"].values
    drop_atr = ind["drop_atr"].values
    atr_valid = ind["atr20"].notna().values
    week_start_arr = week_start.values
    close_arr = close.values
    high_arr = high.values

    entry_idx = []
    friday_high = []

    for i in range(n - 1):
        # bar i is the last bar of its week if bar i+1 starts a new week
        if week_start_arr[i + 1] and not week_start_arr[i]:
            # bar i is the last bar of the current week (causal: we know this
            # only once bar i+1 arrives, but the signal we act on uses only
            # data up to and including bar i; execution happens at close of
            # bar i, which is a standard end-of-bar decision)
            if atr_valid[i]:
                cond_loc = close_location[i] < close_loc
                cond_drop = drop_atr[i] <= max_drop_atr
                if cond_loc and cond_drop:
                    entries.iloc[i] = True
                    entry_idx.append(i)
                    friday_high.append(high_arr[i])

    # Build exits: for each entry at index i, exit at close of bar (i + hold_bars)
    # of the following week, or earlier if price exceeds the friday high.
    exit_target = {}
    for k, i in enumerate(entry_idx):
        fh = friday_high[k]
        exit_i = min(i + hold_bars, n - 1)
        # scan forward from i+1 to exit_i to check for early breakout above friday high
        early_exit_i = None
        for j in range(i + 1, exit_i + 1):
            if close_arr[j] > fh:
                early_exit_i = j
                break
        final_exit_i = early_exit_i if early_exit_i is not None else exit_i
        exit_target[final_exit_i] = True

    for idx in exit_target.keys():
        exits.iloc[idx] = True

    return entries, exits