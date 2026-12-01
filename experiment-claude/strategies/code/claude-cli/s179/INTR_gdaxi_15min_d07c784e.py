import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "stop_atr": (0.5, 4.0, "float"),
    "hold_bars": (4, 40, "int"),
}

# Ventana horaria de solape europeo-americano: constante, no optimizada.
_HOUR_START = 14
_HOUR_END = 17
# Fracción del rango de la barra que define "tercio inferior": constante, no optimizada.
_LOWER_THIRD = 1.0 / 3.0
# Objetivo de salida en múltiplos de ATR sobre la apertura de la barra de entrada: fijo por diseño.
_TARGET_ATR = 0.5


def indicators(df, atr_n, k, vol_mult, stop_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    bar_return = close - prev_close
    ret_atr = bar_return / atr

    vol_avg = volume.rolling(atr_n, min_periods=atr_n).mean()
    vol_ratio = volume / vol_avg

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "true_range": tr,
            "bar_return": bar_return,
            "ret_atr": ret_atr,
            "vol_avg": vol_avg,
            "vol_ratio": vol_ratio,
            "close_pos_in_range": close_pos_in_range,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k, vol_mult, stop_atr, hold_bars):
    ind = indicators(df, atr_n, k, vol_mult, stop_atr, hold_bars)

    in_window = (ind["hour"] >= _HOUR_START) & (ind["hour"] < _HOUR_END)
    capitulation = (
        (ind["ret_atr"] < -k)
        & (ind["vol_ratio"] > vol_mult)
        & (ind["close_pos_in_range"] < _LOWER_THIRD)
    )
    raw_signal = (in_window & capitulation).fillna(False)

    n = len(df)
    open_arr = df["open"].to_numpy()
    close_arr = df["close"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    signal_arr = raw_signal.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_entry = False
    pending_atr = np.nan
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if pending_entry:
            in_position = True
            entry_price = open_arr[i]
            entry_atr = pending_atr
            bars_held = 0
            entries[i] = True
            pending_entry = False
        elif in_position:
            bars_held += 1
            c = close_arr[i]
            target = entry_price + _TARGET_ATR * entry_atr
            stop = entry_price - stop_atr * entry_atr
            hit_target = (not np.isnan(target)) and (c > target)
            hit_stop = (not np.isnan(stop)) and (c < stop)
            hit_time = bars_held >= hold_bars
            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0

        if (not in_position) and (not pending_entry) and i < n - 1:
            a = atr_arr[i]
            if signal_arr[i] and not np.isnan(a):
                pending_entry = True
                pending_atr = a

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits