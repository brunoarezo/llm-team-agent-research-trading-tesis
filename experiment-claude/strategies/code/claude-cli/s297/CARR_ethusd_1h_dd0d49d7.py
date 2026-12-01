import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (30, 150, "int"),
    "pullback_n": (3, 20, "int"),
    "rsi_n": (5, 25, "int"),
    "rsi_thr": (25.0, 55.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, trend_n, pullback_n, rsi_n, rsi_thr, hold_max):
    close = df["close"]

    sma_trend = close.rolling(trend_n).mean()
    close_pullback_ago = close.shift(pullback_n)
    rsi = _rsi(close, rsi_n)
    high_pullback_window = df["high"].rolling(pullback_n).max()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["close_pullback_ago"] = close_pullback_ago
    out["rsi"] = rsi
    out["high_pullback_window"] = high_pullback_window
    out["trend_up"] = (close > sma_trend).astype(float)
    out["pulled_back"] = (close < close_pullback_ago).astype(float)
    out["rsi_low"] = (rsi < rsi_thr).astype(float)
    return out


def generate_signals(df, trend_n, pullback_n, rsi_n, rsi_thr, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, trend_n, pullback_n, rsi_n, rsi_thr, hold_max)

    trend_intact = close > ind["sma_trend"]
    pulled_back = close < ind["close_pullback_ago"]
    rsi_low = ind["rsi"] < rsi_thr

    raw_entry = (trend_intact & pulled_back & rsi_low).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    sma_vals = ind["sma_trend"].values
    high_pb_vals = ind["high_pullback_window"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    pb_high_at_entry = np.nan

    for i in range(n):
        if not in_position:
            if i > 0 and raw_entry_vals[i - 1]:
                in_position = True
                entry_idx = i
                pb_high_at_entry = high_pb_vals[i - 1]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            c = close_vals[i]
            sma = sma_vals[i]

            broke_out = (not np.isnan(pb_high_at_entry)) and (c > pb_high_at_entry)
            lost_trend = (not np.isnan(sma)) and (c < sma)
            time_stop = bars_held >= hold_max

            if broke_out or lost_trend or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                pb_high_at_entry = np.nan

    return entries, exits