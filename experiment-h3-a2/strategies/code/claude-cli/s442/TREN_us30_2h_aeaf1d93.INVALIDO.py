import pandas as pd
import numpy as np

PARAM_SPACE = {
    "low_window": (10, 100, "int"),
    "confirm_lag": (3, 30, "int"),
    "mom_lookback": (8, 70, "int"),
    "exit_window": (5, 35, "int"),
}


def indicators(df, low_window, confirm_lag, mom_lookback, exit_window):
    close = df["close"]
    low = df["low"]

    rolling_low = low.rolling(window=low_window, min_periods=low_window).min()
    rolling_low_lag = rolling_low.shift(confirm_lag)

    rolling_low_rising = rolling_low > rolling_low_lag

    momentum = close - close.shift(mom_lookback)

    exit_channel_low = low.rolling(window=exit_window, min_periods=exit_window).min()

    close_lag = close.shift(confirm_lag)
    close_below_lag = close < close_lag

    out = pd.DataFrame(
        {
            "rolling_low": rolling_low,
            "rolling_low_lag": rolling_low_lag,
            "rolling_low_rising": rolling_low_rising.astype(float),
            "momentum": momentum,
            "exit_channel_low": exit_channel_low,
            "close_below_lag": close_below_lag.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, low_window, confirm_lag, mom_lookback, exit_window):
    close = df["close"]
    low = df["low"]

    rolling_low = low.rolling(window=low_window, min_periods=low_window).min()
    rolling_low_lag = rolling_low.shift(confirm_lag)
    rolling_low_rising = rolling_low > rolling_low_lag

    momentum = close - close.shift(mom_lookback)
    drift_up = momentum > 0

    close_above_floor = close > rolling_low

    entries = rolling_low_rising & drift_up & close_above_floor
    entries = entries.fillna(False)

    exit_channel_low = low.rolling(window=exit_window, min_periods=exit_window).min()
    break_low_channel = close < exit_channel_low

    close_lag = close.shift(confirm_lag)
    close_below_lag = close < close_lag
    structure_fails = (~rolling_low_rising) & close_below_lag

    exits = break_low_channel | structure_fails
    exits = exits.fillna(False)

    return entries, exits