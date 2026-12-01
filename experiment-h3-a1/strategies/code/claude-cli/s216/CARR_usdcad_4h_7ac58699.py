import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 100, "int"),
    "lookback_n": (10, 60, "int"),
    "pullback_min": (0.2, 1.5, "float"),
    "pullback_max": (1.0, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}

_ATR_N = 14  # fijo: no es parámetro libre, solo suaviza el rango verdadero


def indicators(df, trend_n, lookback_n, pullback_min, pullback_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()

    rolling_high = high.rolling(lookback_n, min_periods=lookback_n).max()
    pullback_atr = (rolling_high - close) / atr

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr": atr,
            "rolling_high": rolling_high,
            "pullback_atr": pullback_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, lookback_n, pullback_min, pullback_max, hold_max):
    ind = indicators(df, trend_n, lookback_n, pullback_min, pullback_max, hold_max)
    close = df["close"]

    uptrend = close > ind["sma_trend"]
    pullback_ok = (ind["pullback_atr"] >= pullback_min) & (ind["pullback_atr"] <= pullback_max)
    ready = ind["sma_trend"].notna() & ind["rolling_high"].notna() & ind["atr"].notna()
    raw_entry = (uptrend & pullback_ok & ready).values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    rolling_high_vals = ind["rolling_high"].values

    in_position = False
    entry_level = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close_vals[i] > entry_level or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_level = np.nan
                bars_in_trade = 0
        else:
            if raw_entry[i]:
                entries.iloc[i] = True
                in_position = True
                entry_level = rolling_high_vals[i]
                bars_in_trade = 0

    return entries, exits