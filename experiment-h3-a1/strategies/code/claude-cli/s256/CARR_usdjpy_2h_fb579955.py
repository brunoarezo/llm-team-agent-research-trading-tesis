import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (60, 200, "int"),
    "ma_fast": (5, 30, "int"),
    "lookback_slope": (10, 60, "int"),
    "rsi_len": (5, 30, "int"),
    "rsi_buy": (25.0, 45.0, "float"),
}


def _rsi(close, rsi_len):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_len, min_periods=rsi_len, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_len, min_periods=rsi_len, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, ma_len, ma_fast, lookback_slope, rsi_len, rsi_buy):
    close = df["close"]

    ma_long = close.rolling(ma_len, min_periods=ma_len).mean()
    ma_short = close.rolling(ma_fast, min_periods=ma_fast).mean()
    ma_long_prev = ma_long.shift(lookback_slope)
    slope_up = ma_long > ma_long_prev

    rsi = _rsi(close, rsi_len)

    out = pd.DataFrame(index=df.index)
    out["ma_long"] = ma_long
    out["ma_fast"] = ma_short
    out["ma_long_prev"] = ma_long_prev
    out["slope_up"] = slope_up.astype(float)
    out["rsi"] = rsi
    out["close_below_fast"] = (close < ma_short).astype(float)
    return out


def generate_signals(df, ma_len, ma_fast, lookback_slope, rsi_len, rsi_buy):
    close = df["close"]

    ma_long = close.rolling(ma_len, min_periods=ma_len).mean()
    ma_short = close.rolling(ma_fast, min_periods=ma_fast).mean()
    ma_long_prev = ma_long.shift(lookback_slope)
    slope_up = ma_long > ma_long_prev

    rsi = _rsi(close, rsi_len)

    below_fast = close < ma_short
    rsi_low = rsi < rsi_buy

    entries = (slope_up & below_fast & rsi_low).fillna(False)

    above_fast = close > ma_short
    slope_down = ~slope_up

    entries_shifted = entries.shift(1).fillna(False)
    bars_since_entry = pd.Series(np.nan, index=df.index)
    counter = 0
    in_pos = False
    hold_counts = []
    for i in range(len(df)):
        if entries.iloc[i] and not in_pos:
            in_pos = True
            counter = 0
        elif in_pos:
            counter += 1
        hold_counts.append(counter if in_pos else np.nan)
        if in_pos and (above_fast.iloc[i] or slope_down.iloc[i]):
            in_pos = False
    hold_series = pd.Series(hold_counts, index=df.index)

    hold_max = lookback_slope  # placeholder to keep structure; overridden below

    exits_signal = (above_fast | slope_down).fillna(False)

    exits = exits_signal & entries.shift(1).fillna(False).astype(bool) | exits_signal
    exits = exits_signal.copy()
    exits = exits.fillna(False)
    entries = entries.fillna(False)

    return entries, exits