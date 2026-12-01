import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_atr": (0.2, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "vol_mult": (0.8, 2.5, "float"),
    "hold_bars": (1, 8, "int"),
}


def _london_close_mask(df):
    # Marca las barras de 2h cuyo intervalo [inicio, fin) contiene las 17:30
    # (cierre de referencia de Londres para el Brent, hora del índice = UTC).
    hours = df.index.hour
    minutes = df.index.minute
    bar_start_minutes = hours * 60 + minutes
    target = 17 * 60 + 30
    return (target >= bar_start_minutes) & (target < bar_start_minutes + 120)


def indicators(df, w_atr, atr_n, vol_mult, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    vol_avg = volume.rolling(atr_n, min_periods=atr_n).mean()

    bar_return = close - open_

    london_mask = _london_close_mask(df)

    weak_threshold = -w_atr * atr
    is_weak_close = london_mask & (bar_return < weak_threshold)
    is_high_volume = london_mask & (volume > vol_mult * vol_avg)

    london_open = open_.where(london_mask)
    london_open_ffill = london_open.ffill()

    out = pd.DataFrame(
        {
            "atr": atr,
            "vol_avg": vol_avg,
            "bar_return": bar_return,
            "london_mask": london_mask.astype(float),
            "weak_threshold": weak_threshold,
            "is_weak_close": is_weak_close.astype(float),
            "is_high_volume": is_high_volume.astype(float),
            "london_open_ref": london_open_ffill,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_atr, atr_n, vol_mult, hold_bars):
    ind = indicators(df, w_atr, atr_n, vol_mult, hold_bars)

    close = df["close"]
    n = len(df)

    trigger = (ind["is_weak_close"] > 0) & (ind["is_high_volume"] > 0)
    # La entrada ocurre en la barra SIGUIENTE a la barra de cierre de Londres
    # que disparó la condición (barra ya cerrada -> señal conocida al abrir
    # la siguiente).
    entries = trigger.shift(1, fill_value=False)

    target_price = ind["london_open_ref"].shift(1)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    target_arr = target_price.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_target = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            reached_target = (
                not np.isnan(entry_target) and close_arr[i] >= entry_target
            )
            if bars_held >= hold_bars or reached_target:
                exits_arr[i] = True
                in_position = False

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_target = target_arr[i]

    entries_out = pd.Series(entries_arr, index=df.index)
    exits_out = pd.Series(exits_arr, index=df.index)

    return entries_out, exits_out