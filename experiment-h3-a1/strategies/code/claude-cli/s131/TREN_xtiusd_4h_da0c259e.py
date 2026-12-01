import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (15, 80, "int"),
    "atr_n": (5, 30, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, fast_n, slow_n, atr_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(
        {
            "fast_ma": fast_ma,
            "slow_ma": slow_ma,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_n, slow_n, atr_n, stop_atr):
    ind = indicators(df, fast_n, slow_n, atr_n, stop_atr)
    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    atr = ind["atr"]
    close = df["close"]

    cross_up = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
    trend_confirm = close > slow_ma
    raw_entry = cross_up & trend_confirm

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    fast_vals = fast_ma.values
    slow_vals = slow_ma.values
    close_vals = close.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    in_position = False
    max_close_since_entry = -np.inf

    for i in range(n):
        if not in_position:
            if (
                raw_entry_vals[i]
                and not np.isnan(fast_vals[i])
                and not np.isnan(slow_vals[i])
                and not np.isnan(atr_vals[i])
            ):
                entries.iloc[i] = True
                in_position = True
                max_close_since_entry = close_vals[i]
        else:
            if close_vals[i] > max_close_since_entry:
                max_close_since_entry = close_vals[i]

            ma_exit = fast_vals[i] < slow_vals[i]
            stop_exit = (
                not np.isnan(atr_vals[i])
                and close_vals[i] < max_close_since_entry - stop_atr * atr_vals[i]
            )

            if ma_exit or stop_exit:
                exits.iloc[i] = True
                in_position = False
                max_close_since_entry = -np.inf

    return entries, exits