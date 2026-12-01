import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (13, 23, "int"),
    "exit_hour": (9, 17, "int"),
    "trend_ma": (10, 100, "int"),
    "hold_max": (24, 96, "int"),
}


def indicators(df, entry_hour, exit_hour, trend_ma, hold_max):
    sma = df["close"].rolling(window=trend_ma, min_periods=trend_ma).mean()
    hour = pd.Series(df.index.hour, index=df.index)
    dayofweek = pd.Series(df.index.dayofweek, index=df.index)
    dist_to_trend = df["close"] - sma

    out = pd.DataFrame(
        {
            "sma": sma,
            "hour": hour,
            "dayofweek": dayofweek,
            "dist_to_trend": dist_to_trend,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour, exit_hour, trend_ma, hold_max):
    ind = indicators(df, entry_hour, exit_hour, trend_ma, hold_max)

    is_entry_hour = ind["hour"] == entry_hour
    is_tue_wed_thu = ind["dayofweek"].isin([1, 2, 3])
    above_trend = df["close"] > ind["sma"]

    entries = (is_entry_hour & is_tue_wed_thu & above_trend).astype(bool)

    is_exit_hour = (ind["hour"] == exit_hour).astype(bool)

    entry_group = entries.cumsum()
    bars_since_entry = entry_group.groupby(entry_group).cumcount()
    in_trade_group = entry_group > 0
    forced_exit = (in_trade_group & (bars_since_entry > hold_max)).astype(bool)

    exits = (is_exit_hour | forced_exit).astype(bool)

    return entries, exits