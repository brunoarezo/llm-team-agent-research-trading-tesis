import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "comp_n": (3, 15, "int"),
    "comp_k": (0.5, 1.0, "float"),
    "low_n": (10, 60, "int"),
    "hold_bars": (4, 20, "int"),
}


def indicators(df, atr_n, comp_n, comp_k, low_n, hold_bars):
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

    atr_long = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_short = tr.rolling(comp_n, min_periods=comp_n).mean()

    mid_range = (high + low) / 2.0
    close_strong = close >= mid_range

    rolling_low = low.rolling(low_n, min_periods=low_n).min()

    contraction_ratio = atr_short / atr_long

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_long"] = atr_long
    out["atr_short"] = atr_short
    out["contraction_ratio"] = contraction_ratio
    out["mid_range"] = mid_range
    out["close_strong"] = close_strong
    out["rolling_low"] = rolling_low
    return out


def generate_signals(df, atr_n, comp_n, comp_k, low_n, hold_bars):
    ind = indicators(df, atr_n, comp_n, comp_k, low_n, hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = ind["tr"]
    atr_long = ind["atr_long"]
    contraction_ratio = ind["contraction_ratio"]
    close_strong = ind["close_strong"]
    rolling_low = ind["rolling_low"]

    # Todo evaluado sobre la barra cerrada anterior, señal se aplica a la barra siguiente
    contraction_ok_prev = (contraction_ratio < comp_k).shift(1)
    close_strong_prev = close_strong.shift(1)
    no_breakdown_prev = (close.shift(1) > rolling_low.shift(1))

    entries = contraction_ok_prev & close_strong_prev & no_breakdown_prev
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_low_threshold = np.nan

    entries_arr = entries.to_numpy()
    tr_arr = tr.to_numpy()
    atr_long_arr = atr_long.to_numpy()
    close_arr = close.to_numpy()
    rolling_low_arr = rolling_low.to_numpy()
    exp_k = 1.5  # expansión de volatilidad realizada como múltiplo fijo del ATR de referencia

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx

            expansion = False
            if not np.isnan(tr_arr[i]) and not np.isnan(atr_long_arr[i]):
                expansion = tr_arr[i] > exp_k * atr_long_arr[i]

            time_exit = bars_held >= hold_bars

            invalidation = False
            if not np.isnan(entry_low_threshold):
                invalidation = close_arr[i] < entry_low_threshold

            if expansion or time_exit or invalidation:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_low_threshold = np.nan
                # no reabrir en la misma barra de salida
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_low_threshold = rolling_low_arr[i - 1] if i - 1 >= 0 else np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits