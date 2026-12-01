import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_n": (10, 100, "int"),
    "pull_n": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "pull_k": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, trend_n, pull_n, atr_n, pull_k, hold_max):
    close = df["close"]
    high = df["high"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    atr = _atr(df, atr_n)
    roll_max_high = high.rolling(pull_n, min_periods=pull_n).max()

    drawdown = (roll_max_high - close) / atr.replace(0, np.nan)

    trend_up = close > sma_trend
    stabilizing = close > close.shift(1)
    deep_pullback = drawdown > pull_k

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr": atr,
            "roll_max_high": roll_max_high,
            "drawdown": drawdown,
            "trend_up": trend_up.astype(float),
            "stabilizing": stabilizing.astype(float),
            "deep_pullback": deep_pullback.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, pull_n, atr_n, pull_k, hold_max):
    close = df["close"]
    ind = indicators(df, trend_n, pull_n, atr_n, pull_k, hold_max)

    sma_trend = ind["sma_trend"]
    atr = ind["atr"]
    roll_max_high = ind["roll_max_high"]
    drawdown = ind["drawdown"]

    valid = sma_trend.notna() & atr.notna() & roll_max_high.notna() & drawdown.notna() & (atr > 0)

    raw_entry = (
        valid
        & (close > sma_trend)
        & (drawdown > pull_k)
        & (close > close.shift(1))
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_threshold = np.nan
    bars_held = 0

    close_vals = close.values
    sma_vals = sma_trend.values
    max_vals = roll_max_high.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_threshold = max_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            c = close_vals[i]
            s = sma_vals[i]
            recovered = (not np.isnan(entry_threshold)) and (c > entry_threshold)
            timed_out = bars_held >= hold_max
            broke_trend = (not np.isnan(s)) and (c < s)

            if recovered or timed_out or broke_trend:
                exits.iat[i] = True
                in_position = False
                entry_threshold = np.nan
                bars_held = 0

    return entries, exits