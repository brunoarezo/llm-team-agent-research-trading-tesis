import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "k": (0.2, 2.0, "float"),
    "hold_bars": (4, 40, "int"),
    "session_end_hour": (5, 10, "int"),
}


def _asian_range(df, session_end_hour):
    hour = df.index.hour
    date = df.index.date
    in_session = hour < session_end_hour

    high_masked = df["high"].where(in_session)
    low_masked = df["low"].where(in_session)

    date_series = pd.Series(date, index=df.index)

    running_high = high_masked.groupby(date_series).cummax()
    running_low = low_masked.groupby(date_series).cummin()

    asian_high = running_high.groupby(date_series).ffill()
    asian_low = running_low.groupby(date_series).ffill()

    return asian_high, asian_low, pd.Series(in_session, index=df.index)


def indicators(df, atr_period, k, hold_bars, session_end_hour):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    asian_high, asian_low, in_session = _asian_range(df, session_end_hour)
    asian_mid = (asian_high + asian_low) / 2.0

    threshold = asian_low - k * atr
    distance_below = asian_low - close

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_mid"] = asian_mid
    out["threshold"] = threshold
    out["distance_below_low"] = distance_below
    out["post_session"] = (~in_session).astype(float)
    return out


def generate_signals(df, atr_period, k, hold_bars, session_end_hour):
    ind = indicators(df, atr_period, k, hold_bars, session_end_hour)

    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()
    asian_mid = ind["asian_mid"].to_numpy()
    threshold = ind["threshold"].to_numpy()
    post_session = ind["post_session"].to_numpy().astype(bool)

    n = len(df)
    breach = np.zeros(n, dtype=bool)
    valid = post_session & ~np.isnan(threshold)
    breach[valid] = close[valid] < threshold[valid]

    bullish_bar = close > open_

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_index = -1

    for i in range(1, n):
        if not in_position:
            if (
                breach[i - 1]
                and bullish_bar[i]
                and post_session[i]
                and not np.isnan(asian_mid[i])
            ):
                entries[i] = True
                in_position = True
                entry_index = i
        else:
            bars_held = i - entry_index
            mid = asian_mid[i]
            target_hit = (not np.isnan(mid)) and (close[i] >= mid)
            time_hit = bars_held >= hold_bars
            if target_hit or time_hit:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits