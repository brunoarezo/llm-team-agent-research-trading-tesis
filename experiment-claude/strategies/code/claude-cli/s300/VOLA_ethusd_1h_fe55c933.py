import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_rango": (1.2, 3.5, "float"),
    "ema_n": (5, 40, "int"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, atr_n, k_rango, ema_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    range_ratio = bar_range / atr

    denom = bar_range.replace(0, np.nan)
    close_position = (close - low) / denom

    ema = close.ewm(span=ema_n, adjust=False).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "close_position": close_position,
            "ema": ema,
            "prev_close": prev_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_rango, ema_n, hold_max):
    ind = indicators(df, atr_n, k_rango, ema_n, hold_max)
    close = df["close"]

    panic_bar = (
        (ind["range_ratio"] > k_rango)
        & (ind["close_position"] < (1.0 / 3.0))
        & (close < ind["prev_close"])
    )

    entries = panic_bar.shift(1, fill_value=False)
    entries = entries & entries.notna()
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ema_arr = ind["ema"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            cross_up = close_arr[i] > ema_arr[i]
            timed_out = bars_held >= hold_max
            if cross_up or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits