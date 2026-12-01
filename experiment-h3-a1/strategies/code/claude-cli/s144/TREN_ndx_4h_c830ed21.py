PARAM_SPACE = {
    "fast_ma": (10, 40, "int"),
    "slow_ma": (60, 200, "int"),
    "slope_lb": (5, 30, "int"),
    "pullback_atr": (0.2, 2.5, "float"),
    "atr_n": (7, 30, "int"),
}


def indicators(df, fast_ma, slow_ma, slope_lb, pullback_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(fast_ma).mean()
    sma_slow = close.rolling(slow_ma).mean()
    sma_slow_prev = sma_slow.shift(slope_lb)
    slow_slope = sma_slow - sma_slow_prev

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    pullback_level = sma_fast - pullback_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["slow_slope"] = slow_slope
    out["atr"] = atr
    out["pullback_level"] = pullback_level
    return out


def generate_signals(df, fast_ma, slow_ma, slope_lb, pullback_atr, atr_n):
    ind = indicators(df, fast_ma, slow_ma, slope_lb, pullback_atr, atr_n)

    close = df["close"]
    low = df["low"]

    uptrend = close > ind["sma_slow"]
    slope_positive = ind["slow_slope"] > 0
    close_below_fast = close < ind["sma_fast"]
    low_below_pullback = low < ind["pullback_level"]

    valid = ind["sma_fast"].notna() & ind["sma_slow"].notna() & ind["atr"].notna()

    entries = uptrend & slope_positive & close_below_fast & low_below_pullback & valid
    entries = entries.fillna(False)

    exit_target = close > ind["sma_fast"]
    exit_stop = close < ind["sma_slow"]
    exits = (exit_target | exit_stop) & valid
    exits = exits.fillna(False)

    return entries, exits