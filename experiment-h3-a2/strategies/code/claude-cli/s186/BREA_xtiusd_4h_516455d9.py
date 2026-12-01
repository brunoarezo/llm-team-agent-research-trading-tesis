PARAM_SPACE = {
    "sma_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "pull_atr": (0.3, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, sma_n, atr_n, pull_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sma = close.rolling(sma_n).mean()

    half = max(int(sma_n // 2), 1)
    sma_prev = sma.shift(half)

    prev_high = high.rolling(half).max()
    prev_high_ref = prev_high.shift(1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    pullback = prev_high_ref - close
    pullback_threshold = pull_atr * atr

    bull_regime = (close > sma) & (sma > sma_prev)
    bar_up = close > open_

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_prev"] = sma_prev
    out["atr"] = atr
    out["prev_high_ref"] = prev_high_ref
    out["pullback"] = pullback
    out["pullback_threshold"] = pullback_threshold
    out["bull_regime"] = bull_regime.astype(float)
    out["bar_up"] = bar_up.astype(float)
    return out


def generate_signals(df, sma_n, atr_n, pull_atr, hold_max):
    import pandas as pd

    ind = indicators(df, sma_n, atr_n, pull_atr, hold_max)

    close = df["close"]

    bull_regime = ind["bull_regime"] > 0.5
    bar_up = ind["bar_up"] > 0.5
    pulled_back_enough = ind["pullback"] >= ind["pullback_threshold"]

    valid = ind["sma"].notna() & ind["sma_prev"].notna() & ind["atr"].notna() & ind["prev_high_ref"].notna()

    entries = bull_regime & pulled_back_enough & bar_up & valid
    entries = entries.fillna(False)

    target_hit = close > ind["prev_high_ref"]
    regime_broken = close < ind["sma"]

    exits_signal = (target_hit | regime_broken) & valid
    exits_signal = exits_signal.fillna(False)

    entries_arr = entries.to_numpy()
    exits_signal_arr = exits_signal.to_numpy()
    n = len(df)

    final_entries = [False] * n
    final_exits = [False] * n

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exits_signal_arr[i] or bars_held >= hold_max:
                final_exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                final_entries[i] = True
                in_position = True
                bars_held = 0

    final_entries = pd.Series(final_entries, index=df.index)
    final_exits = pd.Series(final_exits, index=df.index)

    return final_entries, final_exits