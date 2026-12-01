import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (10, 60, "int"),
    "hold_bars": (6, 36, "int"),
    "stop_atr": (1.0, 3.5, "float"),
    "atr_len": (10, 40, "int"),
}


def indicators(df, lookback_bars, hold_bars, stop_atr, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    rolling_max_close = close.shift(1).rolling(window=lookback_bars, min_periods=lookback_bars).max()

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_max_close"] = rolling_max_close
    out["atr"] = atr
    out["breakout_dist"] = close - rolling_max_close
    return out


def generate_signals(df, lookback_bars, hold_bars, stop_atr, atr_len):
    close = df["close"]
    ind = indicators(df, lookback_bars, hold_bars, stop_atr, atr_len)
    rolling_max_close = ind["rolling_max_close"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    breakout_raw = (close > rolling_max_close) & rolling_max_close.notna() & atr.notna()
    breakout = breakout_raw.to_numpy()
    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_level = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_hit = close_vals[i] < stop_level
            time_hit = bars_held >= hold_bars
            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_level = np.nan
            continue

        if breakout[i]:
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            stop_level = entry_price - stop_atr * atr_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits