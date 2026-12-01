import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_len": (10, 60, "int"),
    "range_mult": (1.0, 3.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "exit_len": (3, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, donchian_len, range_mult, vol_mult, exit_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_high_max = high.shift(1).rolling(donchian_len).max()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(donchian_len).mean()

    bar_range = high - low
    vol_sma = volume.rolling(120).mean()

    close_position = (close - low) / bar_range.replace(0, np.nan)

    exit_low_min = low.shift(1).rolling(exit_len).min()

    out = pd.DataFrame(index=df.index)
    out["prev_high_max"] = prev_high_max
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["vol_sma"] = vol_sma
    out["close_position"] = close_position
    out["exit_low_min"] = exit_low_min
    out["range_threshold"] = range_mult * atr
    out["vol_threshold"] = vol_mult * vol_sma
    return out


def generate_signals(df, donchian_len, range_mult, vol_mult, exit_len, hold_max):
    ind = indicators(df, donchian_len, range_mult, vol_mult, exit_len, hold_max)

    close = df["close"]
    volume = df["volume"]

    breakout = close > ind["prev_high_max"]
    expansion = ind["bar_range"] > ind["range_threshold"]
    participation = volume > ind["vol_threshold"]
    upper_close = ind["close_position"] > 0.66

    entry_signal = breakout & expansion & participation & upper_close
    entry_signal = entry_signal.fillna(False)

    entries = pd.Series(False, index=df.index)
    entries.iloc[1:] = entry_signal.iloc[:-1].to_numpy()

    exit_donchian = close < ind["exit_low_min"]
    exit_donchian = exit_donchian.fillna(False)

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entries_arr = entries.to_numpy()
    exit_donchian_arr = exit_donchian.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if exit_donchian_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        if entries_arr[i] and not in_position:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits