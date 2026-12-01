import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_len": (10, 30, "int"),
    "trend_len": (40, 130, "int"),
    "exit_len": (5, 16, "int"),
}


def indicators(df, don_len, trend_len, exit_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.shift(1).rolling(window=don_len, min_periods=don_len).max()
    sma_trend = close.rolling(window=trend_len, min_periods=trend_len).mean()
    exit_low = low.shift(1).rolling(window=exit_len, min_periods=exit_len).min()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["sma_trend"] = sma_trend
    out["exit_low"] = exit_low
    out["atr20"] = atr20
    out["close"] = close
    return out


def generate_signals(df, don_len, trend_len, exit_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, don_len, trend_len, exit_len)
    donchian_high = ind["donchian_high"]
    sma_trend = ind["sma_trend"]
    exit_low = ind["exit_low"]
    atr20 = ind["atr20"]

    breakout = close > donchian_high
    trend_ok = close > sma_trend
    raw_entry = breakout & trend_ok

    entries = raw_entry.fillna(False).shift(1).fillna(False)

    raw_exit_channel = close < exit_low
    exit_channel = raw_exit_channel.fillna(False).shift(1).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_channel_arr = exit_channel.to_numpy()
    close_arr = close.to_numpy(dtype=float)
    high_arr = high.to_numpy(dtype=float)
    low_arr = low.to_numpy(dtype=float)
    atr_arr = atr20.to_numpy(dtype=float)

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    hard_stop_level = np.nan

    for t in range(n):
        if in_position:
            hit_channel_exit = exit_channel_arr[t]
            hit_hard_stop = (
                not np.isnan(hard_stop_level) and close_arr[t] <= hard_stop_level
            )
            if hit_channel_exit or hit_hard_stop:
                exits_arr[t] = True
                in_position = False
                entry_price = np.nan
                hard_stop_level = np.nan
                continue

        if (not in_position) and entries_arr[t]:
            in_position = True
            entry_price = close_arr[t] if t == 0 else close_arr[t - 1] if False else close_arr[t]
            atr_at_entry = atr_arr[t]
            if np.isnan(atr_at_entry):
                hard_stop_level = -np.inf
            else:
                hard_stop_level = entry_price - 4.0 * atr_at_entry

    exits = pd.Series(exits_arr, index=df.index)
    entries = entries & (~exits)

    return entries.fillna(False), exits.fillna(False)