import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_len": (5, 30, "int"),
    "slow_len": (30, 100, "int"),
    "rsi_len": (7, 25, "int"),
    "rsi_th": (30.0, 50.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _rsi(close, length):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)
    return rsi


def indicators(df, fast_len, slow_len, rsi_len, rsi_th, hold_max):
    close = df["close"]

    sma_fast = close.rolling(window=fast_len, min_periods=fast_len).mean()
    sma_slow = close.rolling(window=slow_len, min_periods=slow_len).mean()
    rsi = _rsi(close, rsi_len)

    uptrend = sma_fast > sma_slow
    pullback = (close < sma_fast) | (rsi < rsi_th)

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["rsi"] = rsi
    out["uptrend"] = uptrend.astype(float)
    out["pullback"] = pullback.astype(float)

    return out


def generate_signals(df, fast_len, slow_len, rsi_len, rsi_th, hold_max):
    close = df["close"]

    sma_fast = close.rolling(window=fast_len, min_periods=fast_len).mean()
    sma_slow = close.rolling(window=slow_len, min_periods=slow_len).mean()
    rsi = _rsi(close, rsi_len)

    uptrend = sma_fast > sma_slow
    pullback = (close < sma_fast) | (rsi < rsi_th)

    setup = uptrend & pullback
    setup = setup.fillna(False)

    entries = setup.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    above_fast = close > sma_fast
    above_fast = above_fast.fillna(False)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = bool(above_fast.iloc[i]) or (bars_held >= hold_max)
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

        if not in_position and bool(entries.iloc[i]):
            in_position = True
            entry_idx = i

    entries = entries & (~exits)

    return entries, exits