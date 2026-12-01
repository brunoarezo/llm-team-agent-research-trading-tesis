import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "drop_k": (0.5, 3.0, "float"),
    "range_k": (0.5, 3.0, "float"),
    "exit_n": (5, 30, "int"),
    "hold_max": (3, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, drop_k, range_k, exit_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    tr = _true_range(df)
    # ATR calculado con barras ya cerradas hasta la barra previa (shift(1))
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    close_prev = close.shift(1)
    close_prev2 = close.shift(2)
    range_prev = (high - low).shift(1)

    drop = close_prev2 - close_prev
    drop_threshold = drop_k * atr
    range_threshold = range_k * atr

    # máximo de las últimas exit_n barras previas a la barra actual
    rolling_max_exit = high.rolling(window=exit_n, min_periods=exit_n).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["close_prev"] = close_prev
    out["close_prev2"] = close_prev2
    out["range_prev"] = range_prev
    out["drop"] = drop
    out["drop_threshold"] = drop_threshold
    out["range_threshold"] = range_threshold
    out["rolling_max_exit"] = rolling_max_exit
    return out


def generate_signals(df, atr_n, drop_k, range_k, exit_n, hold_max):
    ind = indicators(df, atr_n, drop_k, range_k, exit_n, hold_max)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr = ind["atr"]
    drop = ind["drop"]
    drop_threshold = ind["drop_threshold"]
    range_threshold = ind["range_threshold"]
    rolling_max_exit = ind["rolling_max_exit"]

    valid = atr.notna()

    cond_drop = drop > drop_threshold
    cond_range = (high - low) < range_threshold

    entries = (cond_drop & cond_range & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    entry_target = np.nan
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    rolling_max_arr = rolling_max_exit.to_numpy()
    drop_threshold_arr = drop_threshold.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_signal = False
            if not np.isnan(rolling_max_arr[i]) and close_arr[i] > rolling_max_arr[i]:
                exit_signal = True
            if not np.isnan(entry_target) and close_arr[i] >= entry_target:
                exit_signal = True
            if bars_in_trade >= hold_max:
                exit_signal = True

            if exit_signal:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_target = np.nan
                bars_in_trade = 0
                # no permitir reentrada en la misma barra de salida
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_target = entry_price + drop_threshold_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits