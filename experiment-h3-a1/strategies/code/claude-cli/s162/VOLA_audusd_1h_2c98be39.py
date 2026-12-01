import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.0, 3.0, "float"),
    "lower_quartile": (0.1, 0.5, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, atr_n, atr_mult, lower_quartile, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    range_pos = (close - low) / bar_range.replace(0, np.nan)

    range_expanded = bar_range > (atr_mult * atr)
    bearish_close = close < close.shift(0) * 0  # placeholder to keep structure explicit (unused)
    bearish = close < df["open"]
    in_lower_quartile = range_pos <= lower_quartile

    panic_bar = range_expanded & bearish & in_lower_quartile

    sma_valuation = close.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_pos"] = range_pos
    out["range_expanded"] = range_expanded.astype(float)
    out["bearish"] = bearish.astype(float)
    out["panic_bar"] = panic_bar.astype(float)
    out["volume_prev"] = volume.shift(1)
    out["volume_curr"] = volume
    out["tick_exhaustion"] = (volume < volume.shift(1)).astype(float)
    out["close_stabilizing"] = (close >= close.shift(1)).astype(float)
    out["sma_valuation"] = sma_valuation
    return out


def generate_signals(df, atr_n, atr_mult, lower_quartile, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    range_pos = (close - low) / bar_range.replace(0, np.nan)

    range_expanded_prev = (bar_range > (atr_mult * atr)).shift(1)
    bearish_prev = (close < open_).shift(1)
    lower_quartile_prev = (range_pos <= lower_quartile).shift(1)

    panic_prev = (range_expanded_prev.fillna(False)
                  & bearish_prev.fillna(False)
                  & lower_quartile_prev.fillna(False))

    tick_exhaustion = volume < volume.shift(1)
    stabilizing = close >= close.shift(1)

    entries = panic_prev & tick_exhaustion & stabilizing
    entries = entries.fillna(False)

    sma_valuation = close.rolling(atr_n, min_periods=atr_n).mean()
    value_reached = close >= sma_valuation
    value_reached = value_reached.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    value_arr = value_reached.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if value_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits