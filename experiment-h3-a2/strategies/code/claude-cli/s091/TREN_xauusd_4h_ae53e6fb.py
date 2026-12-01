import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (10, 40, "int"),
    "n_slow": (40, 120, "int"),
    "n_slope": (5, 25, "int"),
    "rsi_in": (30.0, 55.0, "float"),
    "atr_mult": (1.0, 4.0, "float"),
}


def indicators(df, n_fast, n_slow, n_slope, rsi_in, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(n_fast).mean()
    sma_slow = close.rolling(n_slow).mean()
    sma_slow_ref = sma_slow.shift(n_slope)

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.fillna(50.0)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14, min_periods=14, adjust=False).mean()

    trend_up = (sma_fast > sma_slow) & (sma_slow > sma_slow_ref)
    exit_level = sma_fast + atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["sma_slow_ref"] = sma_slow_ref
    out["rsi"] = rsi
    out["atr"] = atr
    out["trend_up"] = trend_up
    out["exit_level"] = exit_level
    return out


def generate_signals(df, n_fast, n_slow, n_slope, rsi_in, atr_mult):
    ind = indicators(df, n_fast, n_slow, n_slope, rsi_in, atr_mult)
    close = df["close"]

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    trend_up = ind["trend_up"]
    rsi = ind["rsi"]
    exit_level = ind["exit_level"]

    cross_down_fast = (close < sma_fast) & (close.shift(1) >= sma_fast.shift(1))
    rsi_dip = rsi < rsi_in
    pullback = cross_down_fast | rsi_dip

    entries = trend_up & pullback
    entries = entries.fillna(False)

    trend_broken = sma_fast < sma_slow
    take_profit = close > exit_level

    exits = trend_broken | take_profit
    exits = exits.fillna(False)

    valid = sma_slow_valid = ~(sma_fast.isna() | sma_slow.isna() | ind["sma_slow_ref"].isna())
    entries = entries & valid
    exits = exits & valid

    return entries, exits