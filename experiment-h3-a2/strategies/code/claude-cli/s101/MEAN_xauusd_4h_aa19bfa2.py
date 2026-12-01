import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rsi_n": (2, 10, "int"),
    "sma_n": (50, 300, "int"),
    "rsi_low": (10.0, 40.0, "float"),
    "rsi_high": (50.0, 80.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, rsi_n, sma_n, rsi_low, rsi_high, hold_max):
    close = df["close"]
    rsi = _rsi(close, rsi_n)
    sma = close.rolling(sma_n, min_periods=sma_n).mean()
    uptrend = close > sma

    out = pd.DataFrame(index=df.index)
    out["rsi"] = rsi
    out["sma"] = sma
    out["uptrend"] = uptrend.astype(float)
    out["dist_to_sma"] = (close - sma) / sma
    return out


def generate_signals(df, rsi_n, sma_n, rsi_low, rsi_high, hold_max):
    close = df["close"]
    rsi = _rsi(close, rsi_n)
    sma = close.rolling(sma_n, min_periods=sma_n).mean()
    uptrend = close > sma

    valid = rsi.notna() & sma.notna()

    entries = (rsi < rsi_low) & uptrend & valid
    exit_signal = ((rsi > rsi_high) | (~uptrend)) & valid

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0
                continue
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_out, index=df.index)
    entries = entries.fillna(False)
    exits = exits.fillna(False)
    return entries, exits