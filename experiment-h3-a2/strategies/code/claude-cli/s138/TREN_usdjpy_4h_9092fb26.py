import pandas as pd

PARAM_SPACE = {
    "fast": (5, 30, "int"),
    "slow": (20, 80, "int"),
    "atr_n": (5, 30, "int"),
    "pull_k": (0.2, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, fast, slow, atr_n, pull_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(fast).mean()
    sma_slow = close.rolling(slow).mean()

    slow_lag = max(int(slow / 2), 1)
    sma_slow_ref = sma_slow.shift(slow_lag)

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

    pullback_dist = (sma_fast - close) / atr
    uptrend = (close > sma_slow) & (sma_slow > sma_slow_ref)
    exit_level = sma_fast + 0.5 * atr

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["sma_slow_ref"] = sma_slow_ref
    out["atr"] = atr
    out["pullback_dist"] = pullback_dist
    out["uptrend"] = uptrend.astype(float)
    out["exit_level"] = exit_level
    return out


def generate_signals(df, fast, slow, atr_n, pull_k, hold_max):
    ind = indicators(df, fast, slow, atr_n, pull_k, hold_max)
    close = df["close"]
    open_ = df["open"]

    valid = (
        ind["sma_fast"].notna()
        & ind["sma_slow"].notna()
        & ind["sma_slow_ref"].notna()
        & ind["atr"].notna()
    )

    entry_cond = (
        ind["uptrend"].astype(bool)
        & (close < ind["sma_fast"])
        & (ind["pullback_dist"] > pull_k)
        & (close > open_)
        & valid
    )
    exit_target = close > ind["exit_level"]
    exit_structure = close < ind["sma_slow"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(len(df)):
        if not in_position:
            if bool(entry_cond.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            do_exit = (
                bool(exit_target.iloc[i])
                or bool(exit_structure.iloc[i])
                or (bars_held >= hold_max)
            )
            if do_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits