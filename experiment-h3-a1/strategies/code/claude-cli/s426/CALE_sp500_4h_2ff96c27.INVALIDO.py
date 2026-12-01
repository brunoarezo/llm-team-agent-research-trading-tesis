import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (1, 8, "int"),
    "sma_len": (0, 200, "int"),
    "require_weak_close": (0, 1, "int"),
}


def _weekday_series(df):
    # Weekday of each bar's own timestamp (0=Mon ... 6=Sun). Purely a property
    # of the current bar's index value, never uses other rows.
    return pd.Series(df.index.weekday, index=df.index)


def _hypothetical_next_timestamp(df):
    """
    Estimate, for each bar, where the *next* bar would fall in time, using
    only information available up to and including that bar (the median
    spacing between bars observed so far). This lets us flag "this is the
    last bar of Friday" without ever reading a future row's data -- we only
    do arithmetic on the current bar's own timestamp plus a backward-looking
    typical spacing.
    """
    ts = pd.Series(df.index, index=df.index)
    diffs = ts.diff()  # backward difference only (current - previous bar)
    typical = diffs.rolling(20, min_periods=1).median()
    # Before any diff is available, fall back to the smallest observed
    # spacing so far (still causal); if none yet, assume a 4h bar.
    typical = typical.fillna(method=None)
    typical = typical.where(~typical.isna(), pd.Timedelta(hours=4))
    next_ts = ts + typical
    return next_ts


def _thursday_last_close(df, weekday):
    # Last available Thursday close, propagated forward using only past
    # values (ffill carries a PAST value forward in time; it never looks ahead).
    thursday_close = df["close"].where(weekday == 3)
    return thursday_close.ffill()


def indicators(df, hold_bars, sma_len, require_weak_close):
    close = df["close"]
    weekday = _weekday_series(df)
    next_ts = _hypothetical_next_timestamp(df)
    next_weekday = pd.Series(next_ts, index=df.index).dt.weekday

    is_friday_last_bar = (weekday == 4) & (next_weekday != 4)

    if sma_len and sma_len > 0:
        sma = close.rolling(sma_len, min_periods=sma_len).mean()
    else:
        sma = pd.Series(np.nan, index=df.index)

    thursday_last_close = _thursday_last_close(df, weekday)

    out = pd.DataFrame(
        {
            "weekday": weekday.astype(float),
            "is_friday_last_bar": is_friday_last_bar.astype(float),
            "sma": sma,
            "thursday_last_close": thursday_last_close,
            "weak_close_gap": close - thursday_last_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hold_bars, sma_len, require_weak_close):
    close = df["close"]
    ind = indicators(df, hold_bars, sma_len, require_weak_close)

    is_friday_last_bar = ind["is_friday_last_bar"].fillna(0).astype(bool)

    if sma_len and sma_len > 0:
        sma_ok = (close > ind["sma"]).fillna(False)
    else:
        sma_ok = pd.Series(True, index=df.index)

    if require_weak_close and require_weak_close != 0:
        weak_close_ok = (ind["weak_close_gap"] < 0).fillna(False)
    else:
        weak_close_ok = pd.Series(True, index=df.index)

    entries = is_friday_last_bar & sma_ok & weak_close_ok
    entries = entries.fillna(False)

    hb = int(hold_bars) if hold_bars and hold_bars > 0 else 1
    exits = entries.shift(hb, fill_value=False)

    return entries, exits