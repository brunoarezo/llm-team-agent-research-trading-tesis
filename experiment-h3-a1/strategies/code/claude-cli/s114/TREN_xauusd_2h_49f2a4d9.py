import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (10, 60, "int"),
    "atr_fast": (3, 15, "int"),
    "atr_slow": (15, 60, "int"),
    "squeeze_ratio": (0.4, 0.9, "float"),
    "break_n": (5, 30, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def indicators(df, trend_ma, atr_fast, atr_slow, squeeze_ratio, break_n):
    close = df["close"]

    ma = close.rolling(trend_ma).mean()
    ma_shifted = ma.shift(trend_ma // 2)

    atr_f = _atr(df, atr_fast)
    atr_s = _atr(df, atr_slow)
    atr_ratio = atr_f / atr_s

    rolling_high_close = close.rolling(break_n).max()
    is_breakout = close >= rolling_high_close

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_shifted"] = ma_shifted
    out["atr_fast"] = atr_f
    out["atr_slow"] = atr_s
    out["atr_ratio"] = atr_ratio
    out["rolling_high_close"] = rolling_high_close
    out["is_uptrend"] = (close > ma) & (ma > ma_shifted)
    out["is_squeeze"] = atr_ratio < squeeze_ratio
    out["is_breakout"] = is_breakout
    return out


def generate_signals(df, trend_ma, atr_fast, atr_slow, squeeze_ratio, break_n):
    ind = indicators(df, trend_ma, atr_fast, atr_slow, squeeze_ratio, break_n)

    entries = ind["is_uptrend"] & ind["is_squeeze"] & ind["is_breakout"]
    entries = entries.fillna(False)

    close = df["close"]
    exit_trend_break = close < ind["ma"]
    exit_expansion_exhausted = ind["atr_ratio"] > (squeeze_ratio * 2)

    exits = (exit_trend_break | exit_expansion_exhausted).fillna(False)

    max_bars = 40
    bars_since_entry = pd.Series(np.nan, index=df.index)
    last_entry_idx = None
    bars_hold = np.zeros(len(df), dtype=bool)
    count = None
    for i in range(len(df)):
        if entries.iloc[i]:
            count = 0
        elif count is not None:
            count += 1
        if count is not None and count >= max_bars:
            bars_hold[i] = True
            count = None
    time_exit = pd.Series(bars_hold, index=df.index)

    exits = (exits | time_exit).fillna(False)

    return entries, exits