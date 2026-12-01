import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (25, 80, "int"),
    "pull_atr": (0.3, 2.5, "float"),
    "atr_n": (7, 28, "int"),
    "max_hold": (10, 90, "int"),
}


def indicators(df, fast_n, slow_n, pull_atr, atr_n, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema_fast = close.ewm(span=fast_n, adjust=False).mean()
    ema_slow = close.ewm(span=slow_n, adjust=False).mean()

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

    roll_high_fast = high.rolling(fast_n).max()
    drop_from_high = roll_high_fast - close

    trend_up = (ema_fast > ema_slow) & (close > ema_slow)
    shallow_pullback = (
        (close < ema_fast)
        & (close > ema_slow)
        & (drop_from_high < pull_atr * atr)
    )

    out = pd.DataFrame(
        {
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "atr": atr,
            "roll_high_fast": roll_high_fast,
            "drop_from_high": drop_from_high,
            "trend_up": trend_up.astype(float),
            "shallow_pullback": shallow_pullback.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_n, slow_n, pull_atr, atr_n, max_hold):
    ind = indicators(df, fast_n, slow_n, pull_atr, atr_n, max_hold)
    close = df["close"]

    trend_up = ind["trend_up"] > 0.5
    shallow_pullback = ind["shallow_pullback"] > 0.5

    entries = trend_up & shallow_pullback
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    ema_slow = ind["ema_slow"]
    roll_high_fast_ref = ind["roll_high_fast"]

    in_position = False
    entry_idx = -1
    target_level = np.nan

    close_vals = close.values
    ema_slow_vals = ema_slow.values
    roll_high_vals = roll_high_fast_ref.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                # target: max de las fast_n barras previas a la entrada
                target_level = roll_high_vals[i]
        else:
            hit_target = close_vals[i] > target_level
            broke_structure = close_vals[i] < ema_slow_vals[i]
            time_out = (i - entry_idx) >= max_hold

            if hit_target or broke_structure or time_out:
                exits_vals[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits