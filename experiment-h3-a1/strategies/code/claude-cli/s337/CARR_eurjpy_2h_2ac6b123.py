import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (30, 100, "int"),
    "atr_period": (7, 21, "int"),
    "stop_atr": (1.5, 4.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_fast, ma_slow, atr_period, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast = close.rolling(ma_fast).mean()
    slow = close.rolling(ma_slow).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    bullish_trend = fast > slow
    pullback = (close < fast) & (close > slow)
    resumption = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = fast
    out["ma_slow"] = slow
    out["atr"] = atr
    out["bullish_trend"] = bullish_trend.astype(float)
    out["pullback"] = pullback.astype(float)
    out["resumption"] = resumption.astype(float)
    return out


def generate_signals(df, ma_fast, ma_slow, atr_period, stop_atr, hold_max):
    ind = indicators(df, ma_fast, ma_slow, atr_period, stop_atr, hold_max)
    close = df["close"]

    fast = ind["ma_fast"]
    slow = ind["ma_slow"]
    atr = ind["atr"]

    bullish_trend = fast > slow
    pullback = (close < fast) & (close > slow)
    resumption = close > df["open"]

    valid = fast.notna() & slow.notna() & atr.notna()

    entries = bullish_trend & pullback & resumption & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    close_vals = close.values
    slow_vals = slow.values
    atr_vals = atr.values
    entries_vals = entries.values

    exit_flags = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_vals[i]
            s = slow_vals[i]

            stop_price = entry_price - stop_atr * entry_atr if not np.isnan(entry_atr) else -np.inf

            exit_now = False
            if not np.isnan(s) and c < s:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif c <= stop_price:
                exit_now = True

            if exit_now:
                exit_flags[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]
            bars_held = 0

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits