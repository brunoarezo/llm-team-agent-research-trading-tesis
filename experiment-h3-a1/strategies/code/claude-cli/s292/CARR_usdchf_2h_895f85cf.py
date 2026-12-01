import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (60, 200, "int"),
    "pull_n": (10, 40, "int"),
    "rsi_n": (5, 21, "int"),
    "rsi_level": (30.0, 55.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)
    return rsi


def indicators(df, trend_n, pull_n, rsi_n, rsi_level, hold_max):
    close = df["close"]

    trend_ma = close.rolling(trend_n).mean()
    half = max(int(trend_n // 2), 1)
    trend_ma_lag = trend_ma.shift(half)
    trend_up = (close > trend_ma) & (trend_ma > trend_ma_lag)

    pull_ma = close.rolling(pull_n).mean()
    rsi = _rsi(close, rsi_n)

    pullback = close < pull_ma
    rsi_low = rsi < rsi_level

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["trend_ma_lag"] = trend_ma_lag
    out["trend_up"] = trend_up.astype(float)
    out["pull_ma"] = pull_ma
    out["rsi"] = rsi
    out["pullback"] = pullback.astype(float)
    out["rsi_low"] = rsi_low.astype(float)
    return out


def generate_signals(df, trend_n, pull_n, rsi_n, rsi_level, hold_max):
    close = df["close"]

    trend_ma = close.rolling(trend_n).mean()
    half = max(int(trend_n // 2), 1)
    trend_ma_lag = trend_ma.shift(half)
    trend_up = (close > trend_ma) & (trend_ma > trend_ma_lag)

    pull_ma = close.rolling(pull_n).mean()
    rsi = _rsi(close, rsi_n)

    pullback = close < pull_ma
    rsi_low = rsi < rsi_level

    raw_entry = trend_up & pullback & rsi_low
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    pull_ma_vals = pull_ma.to_numpy()
    trend_ma_vals = trend_ma.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    bars_in_pos = 0
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
                entry_idx = i
        else:
            bars_in_pos += 1
            recovered = (not np.isnan(pull_ma_vals[i])) and (close_vals[i] > pull_ma_vals[i])
            regime_broken = (not np.isnan(trend_ma_vals[i])) and (close_vals[i] < trend_ma_vals[i])
            time_stop = bars_in_pos >= hold_max

            if recovered or regime_broken or time_stop:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits