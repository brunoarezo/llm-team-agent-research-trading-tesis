import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dow_combo_idx": (0, 3, "int"),
    "trend_len": (20, 300, "int"),
    "prev_ret_max": (0.001, 1.5, "float"),
    "hold_bars": (2, 12, "int"),
}

# Encodes the grid's suggested two-central-day combinations
# (0=Mon ... 4=Fri). This is a categorical choice expressed as an int so it
# fits the PARAM_SPACE contract.
_DOW_COMBOS = {
    0: (1, 2),      # Tue, Wed
    1: (1, 3),      # Tue, Thu
    2: (2, 3),      # Wed, Thu
    3: (1, 2, 3),   # Tue, Wed, Thu
}


def _dow_combo(dow_combo_idx):
    idx = int(round(dow_combo_idx))
    idx = max(0, min(3, idx))
    return _DOW_COMBOS[idx]


def _base_series(df, trend_len):
    close = df["close"]
    window = max(2, int(round(trend_len)))

    # Calendar-day key, used only for grouping (no price information).
    date_key = pd.Series(df.index.date, index=df.index)

    sma = close.rolling(window=window, min_periods=window).mean()

    # shift(1) is the standard lag operator: at the FIRST bar of a new day
    # this simply equals the close/SMA of the LAST bar of the PREVIOUS
    # (already fully closed) day. No future information is used.
    prev_close = close.shift(1)
    prev_sma = sma.shift(1)

    # Build a one-row-per-day table of each day's last close and bar count.
    # A given day's entry in this table only exists once that day's bars
    # have all already occurred earlier in the dataframe, so reading it
    # from a LATER day (via shift(1)/shift(2) below) never looks ahead.
    daily_last_close_by_day = close.groupby(date_key).last()
    daily_count_by_day = close.groupby(date_key).size()

    prev_day_last_close_by_day = daily_last_close_by_day.shift(1)
    prev_prev_day_last_close_by_day = daily_last_close_by_day.shift(2)
    prev_day_count_by_day = daily_count_by_day.shift(1)

    prev_day_ret_by_day = (
        prev_day_last_close_by_day / prev_prev_day_last_close_by_day
    ) - 1.0

    # Map the (causal) per-day values back onto every row of that day.
    prev_day_ret = date_key.map(prev_day_ret_by_day)
    prev_day_count_est = date_key.map(prev_day_count_by_day)

    # cumcount: running count of bars seen so far *within* the current day,
    # using only the current and earlier rows of the same day. Never looks
    # at future bars of the day.
    bars_since_day_start = close.groupby(date_key).cumcount()

    dow = pd.Series(df.index.dayofweek, index=df.index)

    return {
        "sma": sma,
        "prev_close": prev_close,
        "prev_sma": prev_sma,
        "prev_day_ret": prev_day_ret,
        "prev_day_count_est": prev_day_count_est,
        "bars_since_day_start": bars_since_day_start,
        "dow": dow,
        "date_key": date_key,
    }


def indicators(df, dow_combo_idx, trend_len, prev_ret_max, hold_bars):
    s = _base_series(df, trend_len)
    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = s["sma"]
    out["prev_close"] = s["prev_close"]
    out["prev_sma"] = s["prev_sma"]
    out["prev_day_ret"] = s["prev_day_ret"]
    out["prev_day_count_est"] = s["prev_day_count_est"]
    out["bars_since_day_start"] = s["bars_since_day_start"].astype(float)
    out["dow"] = s["dow"].astype(float)
    return out


def generate_signals(df, dow_combo_idx, trend_len, prev_ret_max, hold_bars):
    s = _base_series(df, trend_len)
    allowed_days = _dow_combo(dow_combo_idx)
    hold = max(1, int(round(hold_bars)))

    is_first_bar = s["bars_since_day_start"] == 0
    dow_ok = s["dow"].isin(allowed_days)
    trend_ok = s["prev_close"] > s["prev_sma"]
    ret_ok = s["prev_day_ret"] < prev_ret_max

    raw_entry = (is_first_bar & dow_ok & trend_ok & ret_ok).fillna(False)
    entries = raw_entry

    # Propagate the entry decision (made at bar 0 of the day) forward through
    # the rest of that same day. cummax only uses the current and earlier
    # rows of the group, so this is a forward fill, not a lookahead.
    entered_today = raw_entry.groupby(s["date_key"]).cummax()

    # Cap the holding window to an ESTIMATE of today's remaining bars, built
    # only from the PREVIOUS (already fully closed) day's bar count -
    # never from today's own (still unfolding) bar count.
    day_size_est = s["prev_day_count_est"].fillna(hold + 1)
    cap = (day_size_est - 1).clip(lower=0)
    exit_pos = np.minimum(float(hold), cap)

    exit_cond = entered_today & (s["bars_since_day_start"] >= exit_pos)
    # Keep only the first bar within each day where the condition becomes true.
    first_hit_rank = exit_cond.groupby(s["date_key"]).cumsum()
    exits = (exit_cond & (first_hit_rank == 1)).fillna(False)

    return entries, exits