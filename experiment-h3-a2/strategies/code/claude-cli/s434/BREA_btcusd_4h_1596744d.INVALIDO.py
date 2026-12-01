import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_bars": (20, 160, "int"),
    "compression_q": (0.15, 0.5, "float"),
    "hold_bars": (6, 36, "int"),
    "stop_atr": (1.5, 4.0, "float"),
}


def indicators(df, range_bars, compression_q, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)

    channel_max = prev_high.rolling(range_bars, min_periods=range_bars).max()
    channel_min = prev_low.rolling(range_bars, min_periods=range_bars).min()

    width = (channel_max - channel_min) / channel_min

    width_quantile = width.rolling(500, min_periods=range_bars).quantile(compression_q)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    is_breakout = close > channel_max
    is_compressed = width <= width_quantile

    out = pd.DataFrame(
        {
            "channel_max": channel_max,
            "channel_min": channel_min,
            "width": width,
            "width_quantile": width_quantile,
            "atr": atr,
            "is_breakout": is_breakout,
            "is_compressed": is_compressed,
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_bars, compression_q, hold_bars, stop_atr):
    ind = indicators(df, range_bars, compression_q, hold_bars, stop_atr)
    close = df["close"]

    entries = (ind["is_breakout"] & ind["is_compressed"]).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    channel_max_arr = ind["channel_max"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    close_arr = close.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_channel_max = np.nan
    entry_close = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            broke_back = close_arr[i] < entry_channel_max
            timed_out = bars_held >= hold_bars
            stop_hit = (
                not np.isnan(entry_atr)
                and entry_atr > 0
                and (entry_close - close_arr[i]) / entry_atr >= stop_atr
            )
            if broke_back or timed_out or stop_hit:
                exits_arr[i] = True
                in_position = False

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_channel_max = channel_max_arr[i]
            entry_close = close_arr[i]
            entry_atr = atr_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits