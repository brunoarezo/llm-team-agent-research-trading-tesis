import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 200, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, n_ma, hold_bars):
    close = df["close"]
    sma = close.rolling(window=n_ma, min_periods=n_ma).mean()
    dist_to_sma = close - sma

    session_close_bar = df.index.hour.isin([20, 21])

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["dist_to_sma"] = dist_to_sma
    out["session_close_bar"] = session_close_bar.astype(int)
    return out


def generate_signals(df, n_ma, hold_bars):
    close = df["close"]
    sma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    session_close_bar = pd.Series(df.index.hour.isin([20, 21]), index=df.index)
    trend_ok = close > sma

    entries = (session_close_bar & trend_ok).fillna(False).astype(bool)
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits