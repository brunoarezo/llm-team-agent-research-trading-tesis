import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (50, 300, "int"),
    "atr_n": (7, 30, "int"),
    "min_range_mult": (0.5, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, ma_len, atr_n, min_range_mult, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # Régimen de largo plazo (solo usa datos pasados/actuales)
    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    # ATR clásico (True Range + media móvil, sin centrar)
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

    bar_range = high - low
    bar_return = close - open_

    # Marca de la barra que cubre la sesión asiática (00:00-04:00 GMT
    # en velas de 4h: se identifica por la hora de apertura del índice)
    is_asian = pd.Series(
        (df.index.hour == 0).astype(float), index=df.index
    )

    range_threshold = min_range_mult * atr

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "bar_range": bar_range,
            "bar_return": bar_return,
            "range_threshold": range_threshold,
            "is_asian": is_asian,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_len, atr_n, min_range_mult, hold_bars, stop_atr):
    ind = indicators(df, ma_len, atr_n, min_range_mult, hold_bars, stop_atr)

    open_ = df["open"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    is_asian = ind["is_asian"].to_numpy() > 0.5
    bearish = df["close"].to_numpy() < df["open"].to_numpy()
    range_ok = ind["bar_range"].to_numpy() >= ind["range_threshold"].to_numpy()
    regime_ok = df["close"].to_numpy() > ind["sma"].to_numpy()
    valid = (~np.isnan(ind["atr"].to_numpy())) & (~np.isnan(ind["sma"].to_numpy()))

    signal_bar = is_asian & bearish & range_ok & regime_ok & valid

    atr_arr = ind["atr"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_entry = False
    bars_held = 0
    ref_open = np.nan
    ref_low = np.nan
    ref_atr = np.nan

    for i in range(n):
        # 1) Ejecutar entrada pendiente (apertura de la barra siguiente
        #    a la barra asiática débil, que cubre la apertura de Londres)
        if pending_entry and not in_position:
            entries[i] = True
            in_position = True
            bars_held = 0
            pending_entry = False

        # 2) Gestionar salida si ya estamos en posición
        elif in_position:
            bars_held += 1
            stop_level = ref_low - stop_atr * ref_atr

            if close[i] > ref_open:
                # recuperación de la concesión del cierre asiático débil
                exits[i] = True
                in_position = False
            elif close[i] < stop_level:
                # stop por debajo del low de la barra señal
                exits[i] = True
                in_position = False
            elif bars_held >= hold_bars:
                # salida por tiempo
                exits[i] = True
                in_position = False

        # 3) Detectar una nueva barra señal solo si estamos planos y sin
        #    entrada pendiente, para no solapar señales
        if signal_bar[i] and not in_position and not pending_entry:
            ref_open = open_[i]
            ref_low = low[i]
            ref_atr = atr_arr[i]
            pending_entry = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits