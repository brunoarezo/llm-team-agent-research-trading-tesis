import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "close_pos": (0.5, 0.85, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_n, range_mult, close_pos, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    # ATR calculado solo con barras PREVIAS (shift adicional evita usar la barra actual)
    atr = tr.rolling(atr_n).mean().shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr
    bar_return = close - open_
    close_position = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "bar_return": bar_return,
            "close_position": close_position,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, range_mult, close_pos, hold_max):
    ind = indicators(df, atr_n, range_mult, close_pos, hold_max)

    # Barra de rango extremo, cierre por debajo de apertura (bajista)
    # pero ya recuperada hacia el tercio superior del rango.
    pattern = (
        (ind["range_ratio"] > range_mult)
        & (df["close"] < df["open"])
        & (ind["close_position"] > close_pos)
    ).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()
    pattern_arr = pattern.to_numpy()

    in_position = False
    entry_high = np.nan
    entry_low = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = high_arr[i] > entry_high
            hit_stop = close_arr[i] < entry_low
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
        else:
            if pattern_arr[i]:
                entries[i] = True
                in_position = True
                entry_high = high_arr[i]
                entry_low = low_arr[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits