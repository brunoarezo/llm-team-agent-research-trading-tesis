import pandas as pd
import numpy as np


PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "range_mult": (1.2, 4.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_max": (3, 30, "int"),
    "stop_atr": (0.3, 3.0, "float"),
}


def indicators(df, atr_n, range_mult, vol_mult, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado con barras hasta la anterior (shift) para que el umbral
    # de la barra de señal no incluya su propio rango en el promedio.
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    volume_avg = volume.rolling(window=atr_n, min_periods=atr_n).mean()
    volume_avg_prev = volume_avg.shift(1)

    bar_range = high - low
    close_pos = (close - low) / bar_range.replace(0.0, np.nan)
    bar_return = close - open_

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "atr_prev": atr_prev,
            "volume_avg_prev": volume_avg_prev,
            "bar_range": bar_range,
            "close_pos": close_pos,
            "bar_return": bar_return,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, range_mult, vol_mult, hold_max, stop_atr):
    ind = indicators(df, atr_n, range_mult, vol_mult, hold_max, stop_atr)

    raw_signal = (
        (ind["bar_range"] > range_mult * ind["atr_prev"])
        & (df["volume"] > vol_mult * ind["volume_avg_prev"])
        & (ind["close_pos"] < 0.33)
        & (ind["bar_return"] < 0.0)
    )
    raw_signal = raw_signal.fillna(False)

    n = len(df)
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    atr_prev = ind["atr_prev"].to_numpy()
    raw_arr = raw_signal.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    target = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = close[i] > target
            hit_time = bars_held >= hold_max
            hit_stop = close[i] < stop_level
            if hit_target or hit_time or hit_stop:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and raw_arr[i] and not np.isnan(atr_prev[i]):
            entries_arr[i] = True
            in_position = True
            bars_held = 0
            target = (high[i] + low[i]) / 2.0
            stop_level = low[i] - stop_atr * atr_prev[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits