import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (20, 80, "int"),
    "ma_period": (10, 40, "int"),
    "k": (0.5, 3.0, "float"),
    "max_hold_bars": (5, 40, "int"),
    "s": (0.5, 3.0, "float"),
}


def indicators(df, atr_period, ma_period, k, max_hold_bars, s):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    ma = close.rolling(ma_period).mean()
    lower_band = ma - k * atr

    hour = pd.Series(df.index.hour, index=df.index)
    in_window = (hour >= 15) & (hour <= 20)

    out = pd.DataFrame(
        {
            "atr": atr,
            "ma": ma,
            "lower_band": lower_band,
            "hour": hour,
            "in_window": in_window,
            "close": close,
            "open": open_,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, ma_period, k, max_hold_bars, s):
    ind = indicators(df, atr_period, ma_period, k, max_hold_bars, s)

    close = df["close"]
    open_ = df["open"]
    atr = ind["atr"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    in_window = ind["in_window"]

    valid = atr.notna() & ma.notna() & lower_band.notna()
    below_band = close < lower_band
    absorption = close > open_

    raw_entry = (in_window & below_band & absorption & valid).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()
    atr_arr = atr.to_numpy()
    valid_arr = valid.to_numpy()

    in_position = False
    entry_price = np.nan
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            c = close_arr[i]
            if valid_arr[i]:
                back_above_ma = c > ma_arr[i]
                time_stop = bars_held >= max_hold_bars
                protective_stop = c < (entry_price - s * atr_arr[i])
                if back_above_ma or time_stop or protective_stop:
                    exits[i] = True
                    in_position = False
                    entry_price = np.nan
                    entry_idx = -1
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits