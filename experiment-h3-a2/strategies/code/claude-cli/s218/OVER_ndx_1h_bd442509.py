import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (13, 17, "int"),
    "reopen_hour": (7, 11, "int"),
}


def indicators(df, entry_hour, reopen_hour):
    hour = pd.Series(df.index.hour, index=df.index, name="hour")
    dist_to_close_hour = (hour - entry_hour).astype(float)
    dist_to_open_hour = (hour - reopen_hour).astype(float)

    return pd.DataFrame(
        {
            "hour": hour,
            "dist_to_close_hour": dist_to_close_hour,
            "dist_to_open_hour": dist_to_open_hour,
        },
        index=df.index,
    )


def generate_signals(df, entry_hour, reopen_hour):
    hour = df.index.hour
    is_trading_day = df.index.dayofweek < 5

    entries = pd.Series((hour == entry_hour) & is_trading_day, index=df.index)
    exits = pd.Series((hour == reopen_hour) & is_trading_day, index=df.index)

    return entries, exits