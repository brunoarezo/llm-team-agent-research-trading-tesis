import pandas as pd
import numpy as np

PARAM_SPACE = {
    "eu_start_hour": (5, 10, "int"),
    "us_start_hour": (10, 16, "int"),
    "q": (0.0, 0.3, "float"),
    "h": (4, 16, "int"),
    "atr_period": (10, 40, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def _session_return(df, eu_start_hour):
    hour = df.index.hour
    date_key = df.index.normalize()
    anchor_raw = df["close"].where(hour == eu_start_hour)
    session_anchor = anchor_raw.groupby(date_key).ffill()
    session_return_price = df["close"] - session_anchor
    return session_anchor, session_return_price


def indicators(df, eu_start_hour, us_start_hour, q, h, atr_period):
    atr = _atr(df, atr_period)
    session_anchor, session_return_price = _session_return(df, eu_start_hour)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_anchor"] = session_anchor
    out["session_return_price"] = session_return_price
    out["hour"] = hour
    return out


def generate_signals(df, eu_start_hour, us_start_hour, q, h, atr_period):
    ind = indicators(df, eu_start_hour, us_start_hour, q, h, atr_period)

    entry_hour = (us_start_hour - 1) % 24
    hour = ind["hour"]

    session_dip = ind["session_return_price"] <= (-q * ind["atr"])
    session_valid = ind["session_return_price"].notna() & ind["atr"].notna()

    entries = (hour == entry_hour) & session_dip & session_valid
    entries = entries.fillna(False)

    exits = entries.shift(h, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits