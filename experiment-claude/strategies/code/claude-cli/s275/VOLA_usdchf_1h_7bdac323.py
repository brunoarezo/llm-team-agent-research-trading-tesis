import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_exp": (1.5, 3.5, "float"),
    "close_pos": (0.15, 0.45, "float"),
    "hold_max": (3, 30, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, atr_n, k_exp, close_pos, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean().shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr

    close_pos_in_range = (close - low) / bar_range.replace(0, np.nan)

    close_min_prev3 = close.shift(1).rolling(3).min()

    bar_mid = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_pos_in_range"] = close_pos_in_range
    out["close_min_prev3"] = close_min_prev3
    out["bar_mid"] = bar_mid

    return out


def generate_signals(df, atr_n, k_exp, close_pos, hold_max, stop_atr):
    ind = indicators(df, atr_n, k_exp, close_pos, hold_max, stop_atr)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr = ind["atr"]
    range_ratio = ind["range_ratio"]
    close_pos_in_range = ind["close_pos_in_range"]
    close_min_prev3 = ind["close_min_prev3"]
    bar_mid = ind["bar_mid"]
    bar_range = ind["bar_range"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    signal_bar = (
        (range_ratio > k_exp)
        & (close_pos_in_range < close_pos)
        & (close < close_min_prev3)
        & atr.notna()
        & bar_range.notna()
        & (bar_range > 0)
    )

    # Entrada en la apertura de la barra siguiente a la señal
    entry_signal = signal_bar.shift(1).fillna(False)

    # Nivel de referencia de la barra de señal (t-1 respecto a la barra de entrada)
    signal_low = low.shift(1)
    signal_atr = atr.shift(1)
    signal_mid = bar_mid.shift(1)

    close_arr = close.to_numpy()
    range_ratio_arr = range_ratio.to_numpy()
    entry_signal_arr = entry_signal.to_numpy()
    signal_low_arr = signal_low.to_numpy()
    signal_atr_arr = signal_atr.to_numpy()
    signal_mid_arr = signal_mid.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    stop_level = np.nan
    mid_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal_arr[i] and not np.isnan(signal_atr_arr[i]):
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
                stop_level = signal_low_arr[i] - stop_atr * signal_atr_arr[i]
                mid_level = signal_mid_arr[i]
        else:
            bars_in_pos += 1
            c = close_arr[i]
            rr = range_ratio_arr[i]

            hit_normalization = (not np.isnan(mid_level)) and (c > mid_level)
            hit_contraction = (not np.isnan(rr)) and (rr < 1.0)
            hit_time = bars_in_pos >= hold_max
            hit_stop = (not np.isnan(stop_level)) and (c < stop_level)

            if hit_normalization or hit_contraction or hit_time or hit_stop:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                stop_level = np.nan
                mid_level = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits