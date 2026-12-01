import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_fast": (5, 30, "int"),
    "atr_slow": (40, 150, "int"),
    "compression_ratio": (0.4, 0.95, "float"),
    "trend_ma": (50, 350, "int"),
    "hold_bars": (3, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_fast, atr_slow, compression_ratio, trend_ma, hold_bars):
    tr = _true_range(df)

    atr_fast_s = tr.rolling(window=atr_fast, min_periods=atr_fast).mean()
    atr_slow_s = tr.rolling(window=atr_slow, min_periods=atr_slow).mean()

    atr_ratio = atr_fast_s / atr_slow_s

    trend_ma_s = df["close"].rolling(window=trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_fast"] = atr_fast_s
    out["atr_slow"] = atr_slow_s
    out["atr_ratio"] = atr_ratio
    out["trend_ma"] = trend_ma_s
    out["above_trend"] = df["close"] > trend_ma_s
    out["compressed"] = atr_ratio < compression_ratio
    out["expanded"] = atr_ratio > 1.0

    return out


def generate_signals(df, atr_fast, atr_slow, compression_ratio, trend_ma, hold_bars):
    ind = indicators(df, atr_fast, atr_slow, compression_ratio, trend_ma, hold_bars)

    compressed = ind["compressed"].fillna(False)
    above_trend = ind["above_trend"].fillna(False)
    expanded = ind["expanded"].fillna(False)

    raw_entry = compressed & above_trend

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    expanded_arr = expanded.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if expanded_arr[i] or bars_in_trade >= hold_bars:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s