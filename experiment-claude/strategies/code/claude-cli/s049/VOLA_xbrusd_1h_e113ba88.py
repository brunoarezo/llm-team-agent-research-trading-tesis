import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "mult_atr": (1.2, 3.5, "float"),
    "ma_n": (5, 40, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, mult_atr, ma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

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
    range_ratio = bar_range / atr.replace(0, np.nan)

    close_position = (close - low) / bar_range.replace(0, np.nan)

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    is_bearish_bar = close < open_
    is_extreme_range = range_ratio > mult_atr
    is_recovered_close = close_position > 0.66

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["ma"] = ma
    out["is_bearish_bar"] = is_bearish_bar.astype(float)
    out["is_extreme_range"] = is_extreme_range.astype(float)
    out["is_recovered_close"] = is_recovered_close.astype(float)

    return out


def generate_signals(df, atr_n, mult_atr, ma_n, hold_max):
    ind = indicators(df, atr_n, mult_atr, ma_n, hold_max)

    setup_bar = (
        (ind["is_extreme_range"] > 0)
        & (ind["is_bearish_bar"] > 0)
        & (ind["is_recovered_close"] > 0)
    )
    setup_bar = setup_bar.fillna(False)

    # Entrada en la apertura de la barra siguiente a la barra de señal
    entries = setup_bar.shift(1).fillna(False)

    close = df["close"]
    ma = ind["ma"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            ma_val = ma.iloc[i]
            exit_by_ma = (not math.isnan(ma_val)) and (close.iloc[i] > ma_val)
            exit_by_time = bars_in_trade >= hold_max
            if exit_by_ma or exit_by_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if entries.iloc[i]:
            in_position = True
            bars_in_trade = 0

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits