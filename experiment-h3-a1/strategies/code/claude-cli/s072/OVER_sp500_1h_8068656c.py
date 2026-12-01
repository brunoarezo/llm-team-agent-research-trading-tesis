import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (30, 300, "int"),
    "hold_bars": (4, 48, "int"),
    "stop_atr": (1.0, 5.0, "float"),
    "atr_len": (5, 30, "int"),
    "entry_hour": (12, 16, "int"),
}


def indicators(df, ma_len, hold_bars, stop_atr, atr_len, entry_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    idx = df.index
    is_friday = pd.Series(idx.dayofweek == 4, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    is_entry_hour = hour == entry_hour

    out = pd.DataFrame(index=idx)
    out["ma"] = ma
    out["atr"] = atr
    out["above_ma"] = (close > ma).astype(float)
    out["is_friday_entry_window"] = (is_friday & is_entry_hour).astype(float)
    return out


def generate_signals(df, ma_len, hold_bars, stop_atr, atr_len, entry_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    idx = df.index
    n = len(df)

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    is_friday = pd.Series(idx.dayofweek == 4, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    is_entry_hour = hour == entry_hour

    above_ma = close > ma
    valid_ma = ma.notna()

    entry_signal = is_friday & is_entry_hour & above_ma & valid_ma

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    atr_arr = atr.to_numpy()
    entry_signal_arr = entry_signal.to_numpy()

    in_position = False
    bars_since_entry = 0
    entry_price = 0.0
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_stop = low_arr[i] < stop_level
            time_exit = bars_since_entry >= hold_bars
            if hit_stop or time_exit:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
                stop_level = -np.inf
                continue

        if not in_position and entry_signal_arr[i]:
            cur_atr = atr_arr[i]
            if np.isnan(cur_atr) or np.isnan(close_arr[i]):
                continue
            entries[i] = True
            in_position = True
            bars_since_entry = 0
            entry_price = close_arr[i]
            stop_level = entry_price - stop_atr * cur_atr

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits