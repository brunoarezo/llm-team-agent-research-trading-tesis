import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_n": (5, 40, "int"),
    "tick_mult": (1.2, 4.0, "float"),
    "rng_mult": (1.2, 4.0, "float"),
    "hold_max": (2, 40, "int"),
}


def indicators(df, act_n, tick_mult, rng_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=act_n, min_periods=act_n).mean()

    vol_avg = volume.rolling(window=act_n, min_periods=act_n).mean()

    mid_range = (high + low) / 2.0

    tick_ratio = volume / vol_avg
    range_ratio = rng / atr
    close_upper_half = (close >= mid_range).astype(float)

    shock = (
        (tick_ratio > tick_mult)
        & (range_ratio > rng_mult)
        & (close_upper_half > 0.5)
    ).astype(float)

    out = pd.DataFrame(
        {
            "range": rng,
            "atr": atr,
            "vol_avg": vol_avg,
            "tick_ratio": tick_ratio,
            "range_ratio": range_ratio,
            "close_upper_half": close_upper_half,
            "shock": shock,
        },
        index=df.index,
    )
    return out


def generate_signals(df, act_n, tick_mult, rng_mult, hold_max):
    ind = indicators(df, act_n, tick_mult, rng_mult, hold_max)

    shock = ind["shock"].fillna(0).astype(bool)
    # Entrar en la barra siguiente al cierre de la barra de choque.
    entries = shock.shift(1).fillna(False).astype(bool)

    rng = ind["range"]
    atr = ind["atr"]
    normalized = (rng < atr).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    normalized_arr = normalized.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if normalized_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits