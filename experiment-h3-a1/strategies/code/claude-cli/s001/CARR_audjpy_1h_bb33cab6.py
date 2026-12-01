import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_period": (100, 300, "int"),
    "rsi_period": (7, 21, "int"),
    "rsi_entry": (25.0, 50.0, "float"),
    "rsi_exit": (55.0, 80.0, "float"),
    "max_bars": (24, 96, "int"),
}


def _rsi(close, period):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~(avg_gain == 0.0) | ~(avg_loss == 0.0), 50.0)
    return rsi


def indicators(df, sma_period, rsi_period, rsi_entry, rsi_exit, max_bars):
    close = df["close"]
    open_ = df["open"]

    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()
    rsi = _rsi(close, rsi_period)
    bar_up = (close - open_)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["rsi"] = rsi
    out["dist_to_sma"] = close - sma
    out["bar_body"] = bar_up
    out["rsi_entry_level"] = rsi_entry
    out["rsi_exit_level"] = rsi_exit
    return out


def generate_signals(df, sma_period, rsi_period, rsi_entry, rsi_exit, max_bars):
    ind = indicators(df, sma_period, rsi_period, rsi_entry, rsi_exit, max_bars)
    close = df["close"]
    open_ = df["open"]
    sma = ind["sma"]
    rsi = ind["rsi"]

    regime_on = close > sma
    regime_off = close < sma
    pullback = rsi < rsi_entry
    bullish_bar = close > open_
    rsi_exhausted = rsi > rsi_exit

    raw_entry = (regime_on & pullback & bullish_bar).fillna(False).to_numpy()
    exit_condition = (rsi_exhausted | regime_off).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_condition[i] or bars_held >= max_bars:
                exits[i] = True
                in_position = False
                bars_held = 0

        if (not in_position) and raw_entry[i]:
            entries[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits