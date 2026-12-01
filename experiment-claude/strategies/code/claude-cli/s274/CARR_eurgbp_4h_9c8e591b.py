import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "pullback_k": (0.3, 2.5, "float"),
    "exit_k": (0.5, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, sma_n, atr_n, pullback_k, exit_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    lookback_n = max(int(sma_n // 4), 2)
    recent_high = high.rolling(window=lookback_n, min_periods=lookback_n).max()

    pullback_dist = recent_high - close
    pullback_threshold = pullback_k * atr
    lower_exit_level = sma - exit_k * atr

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "recent_high": recent_high,
            "pullback_dist": pullback_dist,
            "pullback_threshold": pullback_threshold,
            "lower_exit_level": lower_exit_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_n, atr_n, pullback_k, exit_k, hold_max):
    ind = indicators(df, sma_n, atr_n, pullback_k, exit_k, hold_max)
    close = df["close"]

    sma = ind["sma"]
    recent_high = ind["recent_high"]
    pullback_dist = ind["pullback_dist"]
    pullback_threshold = ind["pullback_threshold"]
    lower_exit_level = ind["lower_exit_level"]

    valid = sma.notna() & recent_high.notna() & lower_exit_level.notna()

    carry_bias_up = close > sma
    deep_pullback = pullback_dist >= pullback_threshold
    entry_cond = (carry_bias_up & deep_pullback & valid).to_numpy()

    breakout_exit = (close > recent_high).to_numpy()
    bias_broken_exit = (close < lower_exit_level).to_numpy()
    valid_arr = valid.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            do_exit = False
            if valid_arr[i] and breakout_exit[i]:
                do_exit = True
            if valid_arr[i] and bias_broken_exit[i]:
                do_exit = True
            if bars_held >= hold_max:
                do_exit = True
            if do_exit:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s