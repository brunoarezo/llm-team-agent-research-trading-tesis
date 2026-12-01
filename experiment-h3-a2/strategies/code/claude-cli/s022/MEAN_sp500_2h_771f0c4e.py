import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "fast_ma": (5, 30, "int"),
    "slow_ma": (30, 120, "int"),
    "dev_atr": (0.5, 3.0, "float"),
    "max_bars": (3, 20, "int"),
}


def indicators(df, n_down, fast_ma, slow_ma, dev_atr, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast_ma_series = close.rolling(fast_ma).mean()
    slow_ma_series = close.rolling(slow_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    down_bar = (close < prev_close).astype(int)
    consecutive_down = down_bar.groupby((down_bar != down_bar.shift(1)).cumsum()).cumsum()
    consecutive_down = consecutive_down.where(down_bar == 1, 0)

    lower_band = fast_ma_series - dev_atr * atr

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma_series
    out["slow_ma"] = slow_ma_series
    out["atr"] = atr
    out["lower_band"] = lower_band
    out["consecutive_down"] = consecutive_down
    return out


def generate_signals(df, n_down, fast_ma, slow_ma, dev_atr, max_bars):
    close = df["close"]
    ind = indicators(df, n_down, fast_ma, slow_ma, dev_atr, max_bars)

    cond_down_streak = ind["consecutive_down"] >= n_down
    cond_below_band = close < ind["lower_band"]
    cond_uptrend = close > ind["slow_ma"]

    entries = cond_down_streak & cond_below_band & cond_uptrend
    entries = entries.fillna(False)

    cross_back = close > ind["fast_ma"]
    cross_back = cross_back.fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0
    entry_idx = None

    entries_arr = entries.to_numpy()
    cross_arr = cross_back.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if cross_arr[i] or bars_held >= max_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits