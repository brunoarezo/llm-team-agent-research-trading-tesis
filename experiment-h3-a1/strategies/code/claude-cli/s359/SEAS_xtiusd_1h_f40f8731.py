import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_entry": (0, 4, "int"),
    "hour_entry": (6, 20, "int"),
    "trend_filter": (10, 100, "int"),
    "hold_bars": (3, 30, "int"),
    "min_gap": (0.0, 0.5, "float"),
}


def indicators(df, dow_entry, hour_entry, trend_filter, hold_bars, min_gap):
    close = df["close"]
    trend_ma = close.rolling(trend_filter, min_periods=trend_filter).mean()
    gap = (close - trend_ma) / trend_ma * 100.0

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["gap_pct"] = gap
    out["dow"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, dow_entry, hour_entry, trend_filter, hold_bars, min_gap):
    close = df["close"]
    trend_ma = close.rolling(trend_filter, min_periods=trend_filter).mean()
    gap = (close - trend_ma) / trend_ma * 100.0

    dow = df.index.dayofweek
    hour = df.index.hour

    is_window = pd.Series((dow == dow_entry) & (hour == hour_entry), index=df.index)
    above_trend = (close > trend_ma) & (gap >= min_gap)

    entries = is_window & above_trend & trend_ma.notna()
    entries = entries.fillna(False)

    bars_since_entry = pd.Series(np.nan, index=df.index)
    exits = pd.Series(False, index=df.index)

    last_entry_idx = -10 ** 9
    for i in range(len(df)):
        if entries.iloc[i]:
            last_entry_idx = i
        if last_entry_idx >= 0 and (i - last_entry_idx) == hold_bars:
            exits.iloc[i] = True

    return entries, exits