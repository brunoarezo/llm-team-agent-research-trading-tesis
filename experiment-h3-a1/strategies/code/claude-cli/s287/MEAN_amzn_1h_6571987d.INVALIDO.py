import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_k": (0.2, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "min_recov": (0.0, 1.0, "float"),
}


def _session_structure(df):
    """Calendar-based session bookkeeping: no price data involved,
    only timestamps, so it never leaks future information."""
    date = df.index.normalize()
    pos_in_day = pd.Series(date, index=df.index).groupby(date).cumcount()
    day_size = pd.Series(date, index=df.index).groupby(date).transform("size")
    is_first_bar = (pos_in_day == 0)
    is_last_bar = (pos_in_day == (day_size - 1))
    return date, is_first_bar, is_last_bar


def indicators(df, gap_k, atr_n, min_recov):
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    date, is_first_bar, is_last_bar = _session_structure(df)

    # ---- Daily aggregates built only from already-closed bars ----
    daily = pd.DataFrame({"date": date, "open": o, "high": h, "low": l, "close": c})
    g = daily.groupby("date")
    daily_high = g["high"].max()
    daily_low = g["low"].min()
    daily_close = g["close"].last()

    # Close of the PREVIOUS completed session, known at the open of day D.
    prior_close_daily = daily_close.shift(1)

    # True range of each finished day, then ATR as a trailing average of
    # atr_n *fully completed* days. Shifting once more guarantees that on
    # day D we only ever use TR values from days strictly before D
    # (day D's own high/low are not yet known when D starts).
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prior_close_daily).abs(),
            (daily_low - prior_close_daily).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_for_day = atr_daily.shift(1)

    # Map the per-day, already-known-at-open values back onto hourly rows.
    atr = pd.Series(atr_for_day.reindex(date).values, index=df.index)
    prior_close = pd.Series(prior_close_daily.reindex(date).values, index=df.index)

    # Gap of the opening bar vs the previous session close, in ATR units.
    # Only meaningful/defined on the first bar of each session.
    gap_raw = (o - prior_close) / atr
    gap_norm = gap_raw.where(is_first_bar, np.nan)

    # Intrabar recovery of the opening bar itself (already closed when used).
    bar_range = (h - l).replace(0.0, np.nan)
    recov_ratio = (c - l) / bar_range
    recov_ratio = recov_ratio.where(is_first_bar, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "prior_close": prior_close,
            "gap_norm": gap_norm,
            "recov_ratio": recov_ratio,
            "is_first_bar": is_first_bar.astype(int),
            "is_last_bar": is_last_bar.astype(int),
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_k, atr_n, min_recov):
    ind = indicators(df, gap_k, atr_n, min_recov)

    entries = (
        (ind["is_first_bar"] == 1)
        & (ind["gap_norm"] < -gap_k)
        & (ind["recov_ratio"] > min_recov)
    ).fillna(False)

    early_recovery = (ind["is_first_bar"] == 0) & (df["close"] >= ind["prior_close"])
    forced_close = ind["is_last_bar"] == 1

    exits = (early_recovery | forced_close).fillna(False)

    return entries, exits