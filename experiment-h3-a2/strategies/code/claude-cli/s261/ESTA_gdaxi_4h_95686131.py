import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_k": (0.3, 2.5, "float"),
    "sma_n": (20, 150, "int"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 4, "int"),
    "session_hour": (12, 20, "int"),
}


def indicators(df, down_k, sma_n, atr_n, hold_bars, session_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    bar_return = close - prev_close

    hour = df.index.hour
    is_session_close_bar = pd.Series(hour == session_hour, index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma": sma,
            "bar_return": bar_return,
            "is_session_close_bar": is_session_close_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, down_k, sma_n, atr_n, hold_bars, session_hour):
    ind = indicators(df, down_k, sma_n, atr_n, hold_bars, session_hour)

    close = df["close"]
    hour = df.index.hour
    is_session_close_bar = hour == session_hour

    not_a_selloff = ind["bar_return"] >= (-down_k * ind["atr"])
    regime_ok = close > ind["sma"]

    valid = ind["atr"].notna() & ind["sma"].notna()

    raw_entry = is_session_close_bar & not_a_selloff & regime_ok & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    entry_idx = np.flatnonzero(raw_entry.to_numpy())
    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if bars_since_entry >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
            continue

        if i in entry_set:
            entries.iloc[i] = True
            in_position = True
            bars_since_entry = 0

    if in_position:
        exits.iloc[-1] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits