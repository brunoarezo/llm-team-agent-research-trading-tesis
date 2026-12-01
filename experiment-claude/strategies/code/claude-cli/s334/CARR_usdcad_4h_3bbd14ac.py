import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_period": (20, 100, "int"),
    "rsi_period": (5, 30, "int"),
    "rsi_entry": (30.0, 55.0, "float"),
    "rsi_exit": (55.0, 80.0, "float"),
    "max_bars": (3, 20, "int"),
}


def _rsi(close, rsi_period):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(window=rsi_period, min_periods=rsi_period).mean()
    avg_loss = loss.rolling(window=rsi_period, min_periods=rsi_period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)
    return rsi


def indicators(df, sma_period, rsi_period, rsi_entry, rsi_exit, max_bars):
    close = df["close"]
    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()
    rsi = _rsi(close, rsi_period)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["rsi"] = rsi
    out["trend_up"] = (close > sma).astype(float)
    out["pullback"] = (rsi < rsi_entry).astype(float)
    out["bar_up"] = (df["close"] > df["open"]).astype(float)
    out["rsi_entry_level"] = rsi_entry
    out["rsi_exit_level"] = rsi_exit
    out["max_bars"] = float(max_bars)
    return out


def generate_signals(df, sma_period, rsi_period, rsi_entry, rsi_exit, max_bars):
    close = df["close"]
    open_ = df["open"]

    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()
    rsi = _rsi(close, rsi_period)

    trend_up = close > sma
    pullback = rsi < rsi_entry
    confirm = close > open_

    raw_entry = (trend_up & pullback & confirm).fillna(False).to_numpy()
    rsi_vals = rsi.to_numpy()
    rsi_exit_hit = (rsi >= rsi_exit).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            do_exit = rsi_exit_hit[i] or (bars_since_entry >= max_bars)
            if do_exit:
                exits[i] = True
                in_position = False
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits