import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_thr": (0.0, 0.01, "float"),
    "hold_bars": (1, 6, "int"),
    "tp_atr": (0.5, 2.0, "float"),
    "atr_n": (20, 80, "int"),
}


def _daily_causal_features(df):
    """Build strictly causal, day-level features and broadcast them onto the
    intraday index. A day's own open/close/return is only ever used starting
    from the NEXT trading day's bars (via shift at the daily level), so no
    bar ever sees information that was not yet fully observed."""
    dates = df.index.normalize()

    # Per-day aggregates (one value per calendar day, built only from that
    # day's own bars, which is fine since we will only expose them to later
    # days further below).
    day_open = df["open"].groupby(dates).first()
    day_close = df["close"].groupby(dates).last()
    day_dow_full = pd.Series(df.index.dayofweek, index=df.index)
    day_dow = day_dow_full.groupby(dates).first()
    day_return = (day_close - day_open) / day_open

    # Shift at the DAILY level: these now represent "the previous trading
    # day" and "two trading days ago", both fully in the past relative to
    # any bar of the current day.
    prev_day_return = day_return.shift(1)
    prev_day_dow = day_dow.shift(1)
    prev_day_close = day_close.shift(1)
    prev_prev_day_close = day_close.shift(2)
    prev_prev_day_dow = day_dow.shift(2)

    # Broadcast the shifted daily values back onto every intraday bar of the
    # corresponding day. Every bar of "today" only ever receives data from
    # strictly earlier, already-finished trading days.
    idx = pd.Index(dates)
    out = pd.DataFrame(index=df.index)
    out["prev_day_return"] = idx.map(prev_day_return).astype(float)
    out["prev_day_dow"] = idx.map(prev_day_dow).astype(float)
    out["prev_day_close"] = idx.map(prev_day_close).astype(float)
    out["prev_prev_day_close"] = idx.map(prev_prev_day_close).astype(float)
    out["prev_prev_day_dow"] = idx.map(prev_prev_day_dow).astype(float)

    # First bar of a new calendar day, detected by comparing the current bar
    # to the PREVIOUS bar only (never looks at future bars).
    dates_series = pd.Series(dates.values)
    prev_bar_date = dates_series.shift(1)
    is_new_day = (dates_series.values != prev_bar_date.values)
    is_new_day[0] = True
    out["is_new_day"] = is_new_day.astype(float)

    return out


def indicators(df, down_thr, hold_bars, tp_atr, atr_n):
    feats = _daily_causal_features(df)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["prev_day_return"] = feats["prev_day_return"]
    out["prev_day_dow"] = feats["prev_day_dow"]
    out["prev_day_close_vs_prev_prev"] = (
        feats["prev_day_close"] - feats["prev_prev_day_close"]
    )
    out["prev_prev_day_dow"] = feats["prev_prev_day_dow"]
    out["is_new_day"] = feats["is_new_day"]
    out["atr"] = atr
    return out


def generate_signals(df, down_thr, hold_bars, tp_atr, atr_n):
    feats = _daily_causal_features(df)
    ind = indicators(df, down_thr, hold_bars, tp_atr, atr_n)

    is_new_day = feats["is_new_day"] > 0.5
    prev_day_dow = feats["prev_day_dow"]
    prev_day_return = feats["prev_day_return"]
    prev_day_close = feats["prev_day_close"]
    prev_prev_day_close = feats["prev_prev_day_close"]
    prev_prev_day_dow = feats["prev_prev_day_dow"]

    # Trigger realized on the FIRST bar of the day that follows a Monday
    # (i.e. Tuesday's opening bar), using only Monday's and Friday's already
    # fully-completed data. This is the causal counterpart of "Monday's
    # weakness, acted upon once it is fully known": by construction nothing
    # here depends on any bar that has not happened yet.
    monday_was_down = prev_day_return < -down_thr
    monday_below_friday = prev_day_close < prev_prev_day_close
    prior_day_was_monday = prev_day_dow == 0
    two_days_ago_was_friday = prev_prev_day_dow == 4

    raw_entry = (
        is_new_day
        & prior_day_was_monday
        & two_days_ago_was_friday
        & monday_was_down.fillna(False)
        & monday_below_friday.fillna(False)
    )
    entries = raw_entry.fillna(False)

    # Scheduled exit: first bar of the day following Tuesday (i.e. the
    # trading day after the entry day), checked the same causal way.
    scheduled_exit = (is_new_day & (prev_day_dow == 1)).fillna(False)

    # Fallback time-based exit (covers a missing Wed/holiday boundary),
    # computed only from past entries (no look-ahead).
    entry_id = entries.cumsum()
    bars_since_entry = entry_id.groupby(entry_id).cumcount()
    bars_since_entry = bars_since_entry.where(entry_id > 0, 0)
    timed_exit = (entry_id > 0) & (bars_since_entry >= hold_bars)

    # Take-profit exit using ATR, referencing only the close at (or after)
    # the entry bar, propagated forward causally with ffill (never bfill).
    entry_close = df["close"].where(entries).ffill()
    atr = ind["atr"]
    tp_exit = (df["close"] >= entry_close + tp_atr * atr).fillna(False)

    exits = (scheduled_exit | timed_exit | tp_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits