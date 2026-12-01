import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 100, "int"),
    "pullback_n": (3, 15, "int"),
    "max_pullback_atr": (0.5, 3.0, "float"),
    "atr_n": (10, 30, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, ma_n, pullback_n, max_pullback_atr, atr_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(pullback_n)
    pullback = prev_close - close  # positivo si el precio retrocedio

    prev_close_1 = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close_1).abs(),
        (low - prev_close_1).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    pullback_in_atr = pullback / atr

    high_ref = high.shift(1).rolling(pullback_n, min_periods=pullback_n).max()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["prev_close"] = prev_close
    out["pullback"] = pullback
    out["atr"] = atr
    out["pullback_in_atr"] = pullback_in_atr
    out["high_ref"] = high_ref
    return out


def generate_signals(df, ma_n, pullback_n, max_pullback_atr, atr_n, hold_bars):
    ind = indicators(df, ma_n, pullback_n, max_pullback_atr, atr_n, hold_bars)
    close = df["close"]

    above_ma = close > ind["ma"]
    recent_pullback = close < ind["prev_close"]
    shallow_pullback = (ind["pullback_in_atr"] > 0) & (ind["pullback_in_atr"] < max_pullback_atr)

    entries_raw = above_ma & recent_pullback & shallow_pullback
    entries_raw = entries_raw.fillna(False)

    valid = ind["ma"].notna() & ind["prev_close"].notna() & ind["atr"].notna()
    entries = entries_raw & valid

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0
    entry_high_ref = np.nan

    idx = df.index
    for i in range(n):
        if in_position:
            bars_held += 1
            time_exit = bars_held >= hold_bars
            breakout_exit = (
                not np.isnan(entry_high_ref) and close.iloc[i] > entry_high_ref
            )
            if time_exit or breakout_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                entry_high_ref = np.nan
        elif entries.iloc[i]:
            in_position = True
            bars_held = 0
            entry_high_ref = ind["high_ref"].iloc[i]

    return entries, exits