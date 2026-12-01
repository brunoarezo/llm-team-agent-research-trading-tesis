import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (20, 100, "int"),
    "slope_n": (3, 30, "int"),
    "exit_k": (0.3, 3.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, ma_fast, ma_slow, slope_n, exit_k, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_fast_s = close.rolling(ma_fast).mean()
    ma_slow_s = close.rolling(ma_slow).mean()

    slope_s = ma_slow_s - ma_slow_s.shift(slope_n)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_s = tr.rolling(14).mean()

    return pd.DataFrame(
        {
            "ma_fast": ma_fast_s,
            "ma_slow": ma_slow_s,
            "slope": slope_s,
            "atr": atr_s,
        },
        index=df.index,
    )


def generate_signals(df, ma_fast, ma_slow, slope_n, exit_k, max_hold):
    ind = indicators(df, ma_fast, ma_slow, slope_n, exit_k, max_hold)

    fast = ind["ma_fast"].to_numpy()
    slow = ind["ma_slow"].to_numpy()
    slope = ind["slope"].to_numpy()
    atr = ind["atr"].to_numpy()
    close = df["close"].to_numpy()
    openp = df["open"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if np.isnan(fast[i]) or np.isnan(slow[i]) or np.isnan(slope[i]) or np.isnan(atr[i]):
            continue

        if in_position:
            bars_held += 1
            take_profit_level = fast[i] + exit_k * atr[i]
            cond_take_profit = close[i] > take_profit_level
            cond_trend_break = close[i] < slow[i]
            cond_time_out = bars_held >= max_hold

            if cond_take_profit or cond_trend_break or cond_time_out:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            uptrend = fast[i] > slow[i]
            slope_up = slope[i] > 0
            pullback = (close[i] < fast[i]) and (close[i] > slow[i])
            turning_up = close[i] > openp[i]

            if uptrend and slope_up and pullback and turning_up:
                entries[i] = True
                in_position = True
                bars_held = 0

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)