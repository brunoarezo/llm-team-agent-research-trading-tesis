import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_mult": (0.5, 3.5, "float"),
    "lookback": (15, 150, "int"),
    "min_bars": (2, 20, "int"),
    "stop_mult": (3.0, 8.0, "float"),
}


def _day_vwap_and_bar_index(df):
    day_id = df.index.normalize()
    day_id_series = pd.Series(day_id, index=df.index)

    pv = df["close"] * df["volume"]
    cum_pv = pv.groupby(day_id_series).cumsum()
    cum_vol = df["volume"].groupby(day_id_series).cumsum()
    vwap = cum_pv / cum_vol.replace(0, np.nan)

    bar_idx = df.groupby(day_id_series).cumcount()

    return vwap, bar_idx, day_id_series


def _atr(df, lookback):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=lookback, min_periods=lookback).mean()
    return atr


def indicators(df, entry_mult, lookback, min_bars, stop_mult):
    vwap, bar_idx, day_id_series = _day_vwap_and_bar_index(df)
    atr = _atr(df, lookback)

    d = (df["close"] - vwap) / atr.replace(0, np.nan)

    # New-day flag: True on the first bar of each trading day (only known
    # using the current bar's own day id vs. the previous bar's day id,
    # never anything from the future).
    is_new_day = day_id_series.ne(day_id_series.shift(1))
    is_new_day.iloc[0] = False  # first bar overall is not treated as a reset event

    out = pd.DataFrame(index=df.index)
    out["vwap"] = vwap
    out["atr"] = atr
    out["d"] = d
    out["bar_idx"] = bar_idx
    out["is_new_day"] = is_new_day.astype(float)
    return out


def generate_signals(df, entry_mult, lookback, min_bars, stop_mult):
    ind = indicators(df, entry_mult, lookback, min_bars, stop_mult)

    d = ind["d"]
    vwap = ind["vwap"]
    bar_idx = ind["bar_idx"]
    is_new_day = ind["is_new_day"] > 0.5

    valid = d.notna() & vwap.notna()

    entries = valid & (d <= -entry_mult) & (bar_idx >= min_bars)

    gap_closed = df["close"] >= vwap
    gap_widened = valid & (d <= -stop_mult)

    # Force-close any carried position as soon as a new trading day starts
    # (detected purely from the current bar's day id vs. the prior bar's -
    # no information from bars that haven't happened yet). This guarantees
    # the position never survives past the day in which it was opened,
    # without peeking ahead to find "the last bar" of the current day.
    exits = gap_closed.fillna(False) | gap_widened.fillna(False) | is_new_day

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits