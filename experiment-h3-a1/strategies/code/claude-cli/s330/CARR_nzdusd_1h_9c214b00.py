import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (8, 40, "int"),
    "slow_ma": (40, 150, "int"),
    "atr_len": (7, 30, "int"),
    "pullback_atr": (0.3, 2.5, "float"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, fast_ma, slow_ma, atr_len, pullback_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema_fast = close.ewm(span=fast_ma, adjust=False).mean()
    ema_slow = close.ewm(span=slow_ma, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    lookback = max(slow_ma // 2, 1)
    ema_slow_lag = ema_slow.shift(lookback)
    slope_up = ema_slow > ema_slow_lag

    pullback_level = ema_fast - pullback_atr * atr

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["atr"] = atr
    out["ema_slow_lag"] = ema_slow_lag
    out["slope_up"] = slope_up.astype(float)
    out["pullback_level"] = pullback_level
    out["structure_up"] = ((close > ema_slow) & slope_up).astype(float)
    out["pullback_hit"] = (close <= pullback_level).astype(float)

    return out


def generate_signals(df, fast_ma, slow_ma, atr_len, pullback_atr, hold_bars):
    ind = indicators(df, fast_ma, slow_ma, atr_len, pullback_atr, hold_bars)
    close = df["close"]

    structure_up = ind["structure_up"].astype(bool)
    pullback_hit = ind["pullback_hit"].astype(bool)

    valid = ind["ema_slow_lag"].notna() & ind["atr"].notna()

    entries = structure_up & pullback_hit & valid
    entries = entries.fillna(False)

    ema_fast = ind["ema_fast"]
    ema_slow = ind["ema_slow"]

    back_to_fast_ma = close >= ema_fast
    structure_broken = close < ema_slow

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    back_to_fast_arr = back_to_fast_ma.to_numpy()
    structure_broken_arr = structure_broken.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if back_to_fast_arr[i] or structure_broken_arr[i] or bars_in_trade >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits