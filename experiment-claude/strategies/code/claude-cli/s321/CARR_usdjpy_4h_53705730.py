import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_lenta": (20, 100, "int"),
    "slope_n": (5, 40, "int"),
    "rsi_n": (5, 30, "int"),
    "rsi_umbral": (20.0, 45.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_lenta, slope_n, rsi_n, rsi_umbral, hold_max):
    close = df["close"]
    open_ = df["open"]

    ma_slow = close.rolling(ma_lenta).mean()
    ma_slope = ma_slow - ma_slow.shift(slope_n)

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(rsi_n).mean()
    avg_loss = loss.rolling(rsi_n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)

    bullish_bar = (close > open_).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ma_slow"] = ma_slow
    out["ma_slope"] = ma_slope
    out["rsi"] = rsi
    out["bullish_bar"] = bullish_bar
    out["close_vs_ma"] = close - ma_slow
    return out


def generate_signals(df, ma_lenta, slope_n, rsi_n, rsi_umbral, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, ma_lenta, slope_n, rsi_n, rsi_umbral, hold_max)
    ma_slow = ind["ma_slow"]
    ma_slope = ind["ma_slope"]
    rsi = ind["rsi"]

    uptrend = (close > ma_slow) & (ma_slope > 0)
    pullback = rsi < rsi_umbral
    resumed = close > open_

    entry_cond = (uptrend & pullback & resumed).fillna(False).to_numpy()

    rsi_exit = (rsi > 55.0).fillna(False).to_numpy()
    trend_broken = (close < ma_slow).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if rsi_exit[i] or trend_broken[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits