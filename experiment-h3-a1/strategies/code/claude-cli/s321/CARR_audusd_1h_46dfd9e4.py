import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_slow": (50, 250, "int"),
    "sma_lookback": (5, 40, "int"),
    "rsi_n": (5, 30, "int"),
    "rsi_buy": (20.0, 45.0, "float"),
    "rsi_exit": (45.0, 70.0, "float"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, sma_slow, sma_lookback, rsi_n, rsi_buy, rsi_exit):
    close = df["close"]

    sma = close.rolling(sma_slow, min_periods=sma_slow).mean()
    sma_rising = sma > sma.shift(sma_lookback)

    rsi = _rsi(close, rsi_n)

    uptrend = (close > sma) & sma_rising

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_rising"] = sma_rising.astype(float)
    out["rsi"] = rsi
    out["uptrend"] = uptrend.astype(float)
    return out


def generate_signals(df, sma_slow, sma_lookback, rsi_n, rsi_buy, rsi_exit):
    ind = indicators(df, sma_slow, sma_lookback, rsi_n, rsi_buy, rsi_exit)

    uptrend = ind["uptrend"] > 0.5
    rsi = ind["rsi"]

    entries = uptrend & (rsi < rsi_buy)
    entries = entries.fillna(False)

    exit_signal = (rsi > rsi_exit).fillna(False)

    exits = exit_signal.copy()

    return entries, exits