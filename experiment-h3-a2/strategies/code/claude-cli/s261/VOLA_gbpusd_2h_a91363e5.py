import pandas as pd
import numpy as np

PARAM_SPACE = {
    "kelt_n": (10, 30, "int"),
    "kelt_mult": (1.5, 3.5, "float"),
    "act_n": (10, 40, "int"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, kelt_n, kelt_mult, act_n, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ema = close.ewm(span=kelt_n, adjust=False, min_periods=kelt_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(span=kelt_n, adjust=False, min_periods=kelt_n).mean()

    upper = ema + kelt_mult * atr
    lower = ema - kelt_mult * atr

    recent_median = volume.rolling(act_n, min_periods=act_n).median()
    base_median = volume.rolling(200, min_periods=200).median()
    low_activity = recent_median < base_median

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["atr"] = atr
    out["upper"] = upper
    out["lower"] = lower
    out["recent_vol_median"] = recent_median
    out["base_vol_median"] = base_median
    out["low_activity"] = low_activity.astype(float)

    return out


def generate_signals(df, kelt_n, kelt_mult, act_n, max_hold):
    close = df["close"]

    ind = indicators(df, kelt_n, kelt_mult, act_n, max_hold)
    upper = ind["upper"]
    ema = ind["ema"]
    low_activity = ind["low_activity"].astype(bool)

    close_prev1 = close.shift(1)
    upper_prev1 = upper.shift(1)
    close_prev2 = close.shift(2)
    upper_prev2 = upper.shift(2)
    low_activity_prev1 = low_activity.shift(1)

    breakout_now = close_prev1 > upper_prev1
    inside_before = close_prev2 <= upper_prev2

    entries = (
        low_activity_prev1.fillna(False)
        & breakout_now.fillna(False)
        & inside_before.fillna(False)
    )
    entries = entries.fillna(False)

    cross_below_ema = (close < ema) & (close.shift(1) >= ema.shift(1))
    cross_below_ema = cross_below_ema.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    cross_arr = cross_below_ema.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if cross_arr[i] or bars_in_trade >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits