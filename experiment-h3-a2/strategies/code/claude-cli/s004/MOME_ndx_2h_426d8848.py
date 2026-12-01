import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_window": (10, 40, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_window": (10, 40, "int"),
    "exit_window": (5, 20, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, breakout_window, vol_mult, vol_window, exit_window, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    entry_channel_high = high.shift(1).rolling(window=breakout_window, min_periods=breakout_window).max()
    exit_channel_low = low.shift(1).rolling(window=exit_window, min_periods=exit_window).min()
    vol_avg = volume.shift(1).rolling(window=vol_window, min_periods=vol_window).mean()
    vol_ratio = volume / vol_avg

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr20 = true_range.shift(1).rolling(window=20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["entry_channel_high"] = entry_channel_high
    out["exit_channel_low"] = exit_channel_low
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["atr20"] = atr20
    return out


def generate_signals(df, breakout_window, vol_mult, vol_window, exit_window, stop_atr):
    ind = indicators(df, breakout_window, vol_mult, vol_window, exit_window, stop_atr)

    close = df["close"].to_numpy(copy=True)
    high = df["high"].to_numpy(copy=True)
    entry_channel_high = ind["entry_channel_high"].to_numpy(copy=True)
    exit_channel_low = ind["exit_channel_low"].to_numpy(copy=True)
    vol_ratio = ind["vol_ratio"].to_numpy(copy=True)
    atr20 = ind["atr20"].to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    highest_since_entry = -np.inf

    for i in range(n):
        if (
            np.isnan(entry_channel_high[i])
            or np.isnan(exit_channel_low[i])
            or np.isnan(vol_ratio[i])
            or np.isnan(atr20[i])
        ):
            continue

        if not in_position:
            breakout = close[i] > entry_channel_high[i]
            vol_confirm = vol_ratio[i] > vol_mult
            if breakout and vol_confirm:
                entries[i] = True
                in_position = True
                highest_since_entry = high[i]
        else:
            if high[i] > highest_since_entry:
                highest_since_entry = high[i]
            channel_exit = close[i] < exit_channel_low[i]
            stop_exit = close[i] < (highest_since_entry - stop_atr * atr20[i])
            if channel_exit or stop_exit:
                exits[i] = True
                in_position = False
                highest_since_entry = -np.inf

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s