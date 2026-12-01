import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 100, "int"),
    "atr_n": (7, 28, "int"),
    "squeeze_q": (0.5, 0.9, "float"),
    "breakout_n": (5, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, trend_n, atr_n, squeeze_q, breakout_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n).mean()
    sma_trend_lag = sma_trend.shift(trend_n // 2)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_n, min_periods=atr_n, adjust=False).mean()

    median_atr = atr.rolling(5 * atr_n).median()
    squeeze_threshold = squeeze_q * median_atr

    rolling_high_close = close.rolling(breakout_n).max()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_lag"] = sma_trend_lag
    out["atr"] = atr
    out["median_atr"] = median_atr
    out["squeeze_threshold"] = squeeze_threshold
    out["rolling_high_close"] = rolling_high_close
    return out


def generate_signals(df, trend_n, atr_n, squeeze_q, breakout_n, hold_max):
    close = df["close"]
    ind = indicators(df, trend_n, atr_n, squeeze_q, breakout_n, hold_max)

    uptrend = (close > ind["sma_trend"]) & (ind["sma_trend"] > ind["sma_trend_lag"])
    squeeze = ind["atr"] < ind["squeeze_threshold"]
    breakout = close >= ind["rolling_high_close"]

    valid = ind["sma_trend"].notna() & ind["sma_trend_lag"].notna() & ind["median_atr"].notna()

    entries = uptrend & squeeze & breakout & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_atr = np.nan

    close_vals = close.values
    sma_vals = ind["sma_trend"].values
    atr_vals = ind["atr"].values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            trend_break = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            atr_expand = (not np.isnan(atr_vals[i])) and (not np.isnan(entry_atr)) and (
                atr_vals[i] > 1.8 * entry_atr
            )
            time_stop = bars_held >= hold_max

            if trend_break or atr_expand or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_atr = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                entry_atr = atr_vals[i]

    return entries, exits