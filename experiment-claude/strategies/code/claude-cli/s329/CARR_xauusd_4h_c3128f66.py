import pandas as pd
import numpy as np

PARAM_SPACE = {
    "long_ma": (100, 300, "int"),
    "short_ma": (10, 40, "int"),
    "rsi_period": (7, 21, "int"),
    "rsi_threshold": (35.0, 55.0, "float"),
    "max_hold": (5, 25, "int"),
}


def _rsi(close, period):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, long_ma, short_ma, rsi_period, rsi_threshold, max_hold):
    close = df["close"]

    ma_long = close.rolling(window=long_ma, min_periods=long_ma).mean()
    ma_short = close.rolling(window=short_ma, min_periods=short_ma).mean()
    rsi = _rsi(close, rsi_period)

    uptrend = close > ma_long
    pullback = close < ma_short
    rsi_ok = rsi < rsi_threshold

    out = pd.DataFrame(index=df.index)
    out["ma_long"] = ma_long
    out["ma_short"] = ma_short
    out["rsi"] = rsi
    out["uptrend"] = uptrend.astype(float)
    out["pullback"] = pullback.astype(float)
    out["rsi_ok"] = rsi_ok.astype(float)

    return out


def generate_signals(df, long_ma, short_ma, rsi_period, rsi_threshold, max_hold):
    close = df["close"]
    ind = indicators(df, long_ma, short_ma, rsi_period, rsi_threshold, max_hold)

    uptrend = ind["uptrend"] > 0.5
    pullback = ind["pullback"] > 0.5
    rsi_ok = ind["rsi_ok"] > 0.5

    valid = ind["ma_long"].notna() & ind["ma_short"].notna() & ind["rsi"].notna()

    entry_signal = uptrend & pullback & rsi_ok & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_above_short = close > ind["ma_short"]

    for i in range(n):
        if not in_position:
            if entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_by_ma = bool(close_above_short.iloc[i])
            exit_by_time = bars_in_trade >= max_hold
            if exit_by_ma or exit_by_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits