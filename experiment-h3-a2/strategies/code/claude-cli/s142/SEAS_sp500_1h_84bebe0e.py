import pandas as pd


PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "presion_k": (0.1, 2.0, "float"),
}


def _session_hours(df):
    idx = df.index
    dates = idx.normalize()
    hours = pd.Series(idx.hour, index=idx)
    grouped = hours.groupby(dates)
    open_hour = int(grouped.first().mode().iloc[0])
    close_hour = int(grouped.last().mode().iloc[0])
    return open_hour, close_hour


def indicators(df, atr_n, presion_k):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    hl = high - low
    hc = (high - prev_close).abs()
    lc = (low - prev_close).abs()
    true_range = pd.concat([hl, hc, lc], axis=1).max(axis=1)

    atr = true_range.rolling(atr_n).mean()
    atr_prev = atr.shift(1)

    bar_return = close - open_
    entry_threshold = -presion_k * atr_prev

    open_hour, close_hour = _session_hours(df)
    is_session_open = (df.index.hour == open_hour).astype(int)
    is_session_close = (df.index.hour == close_hour).astype(int)

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr": atr,
            "atr_prev": atr_prev,
            "bar_return": bar_return,
            "entry_threshold": entry_threshold,
            "is_session_open": is_session_open,
            "is_session_close": is_session_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, presion_k):
    ind = indicators(df, atr_n, presion_k)

    is_session_close = ind["is_session_close"].astype(bool)
    is_session_open = ind["is_session_open"].astype(bool)

    condicion_venta_terminal = ind["bar_return"] < ind["entry_threshold"]

    entries = (is_session_close & condicion_venta_terminal).fillna(False)
    exits = is_session_open.fillna(False)
    exits = exits & ~entries

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits