import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (8, 32, "int"),          # ventana para media, desviación y ATR (centro ~20)
    "k": (1.0, 3.0, "float"),     # multiplicador de desviaciones para la banda inferior (centro ~2.0)
    "atr_mult": (0.8, 2.2, "float"),  # múltiplo de ATR que debe superar el rango de la barra (centro ~1.5)
    "hold_max": (3, 30, "int"),   # máximo de barras en posición antes de salir por tiempo (centro ~15)
}


def indicators(df, n, k, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std()
    lower_band = ma - k * std

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n, min_periods=n).mean()

    bar_range = high - low
    bar_return = close - close.shift(1)

    out = pd.DataFrame(
        {
            "ma": ma,
            "std": std,
            "lower_band": lower_band,
            "atr": atr,
            "bar_range": bar_range,
            "bar_return": bar_return,
            "range_over_atr": bar_range / atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, k, atr_mult, hold_max):
    close = df["close"]
    ind = indicators(df, n, k, atr_mult, hold_max)

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    atr = ind["atr"]
    bar_range = ind["bar_range"]
    bar_return = ind["bar_return"]

    raw_entry = (
        (close < lower_band)
        & (bar_return < 0)
        & (bar_range > atr_mult * atr)
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.values
    ma_vals = ma.values
    raw_entry_vals = raw_entry.values

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            ma_i = ma_vals[i]
            reached_target = (not np.isnan(ma_i)) and (close_vals[i] > ma_i)
            timed_out = bars_held >= hold_max
            if reached_target or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits