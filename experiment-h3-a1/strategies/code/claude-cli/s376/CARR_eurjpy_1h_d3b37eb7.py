import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_len": (10, 80, "int"),
    "dd_len": (10, 60, "int"),
    "atr_len": (5, 30, "int"),
    "dd_max": (0.5, 4.0, "float"),
}


def indicators(df, sma_len, dd_len, atr_len, dd_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma = close.rolling(sma_len).mean()

    rolling_max_close = close.rolling(dd_len).max()
    drawdown = rolling_max_close - close

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    dd_threshold = dd_max * atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["rolling_max_close"] = rolling_max_close
    out["drawdown"] = drawdown
    out["atr"] = atr
    out["dd_threshold"] = dd_threshold
    out["above_sma"] = close > sma
    out["below_sma"] = close < sma
    out["dd_ok"] = drawdown < dd_threshold
    out["dd_breach"] = drawdown >= dd_threshold

    return out


def generate_signals(df, sma_len, dd_len, atr_len, dd_max):
    ind = indicators(df, sma_len, dd_len, atr_len, dd_max)

    above_sma = ind["above_sma"].fillna(False)
    below_sma = ind["below_sma"].fillna(False)
    dd_ok = ind["dd_ok"].fillna(False)
    dd_breach = ind["dd_breach"].fillna(False)

    entries = above_sma & dd_ok
    exits = below_sma | dd_breach

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits