import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
    "ma_trend": (20, 120, "int"),
}


def indicators(df, entry_n, exit_n, ma_trend):
    close = df["close"]

    # Máximo/mínimo de las últimas N barras EXCLUYENDO la barra actual
    upper_channel = close.shift(1).rolling(window=entry_n, min_periods=entry_n).max()
    lower_channel = close.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    trend_ma = close.rolling(window=ma_trend, min_periods=ma_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["trend_ma"] = trend_ma
    out["close"] = close
    return out


def generate_signals(df, entry_n, exit_n, ma_trend):
    ind = indicators(df, entry_n, exit_n, ma_trend)

    close = ind["close"]
    upper_channel = ind["upper_channel"]
    lower_channel = ind["lower_channel"]
    trend_ma = ind["trend_ma"]

    valid = upper_channel.notna() & lower_channel.notna() & trend_ma.notna()

    entries = (close > upper_channel) & (close > trend_ma) & valid
    exits = ((close < lower_channel) | (close < trend_ma)) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits