import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 40, "int"),
    "range_mult": (1.2, 3.5, "float"),
    "vol_mult": (1.2, 3.5, "float"),
    "max_hold": (5, 40, "int"),
    "stop_atr_mult": (0.2, 2.0, "float"),
}


def indicators(df, lookback, range_mult, vol_mult, max_hold, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango de la barra y su media móvil reciente (solo datos pasados/actuales).
    bar_range = high - low
    range_ma = bar_range.rolling(lookback, min_periods=lookback).mean()

    # Posición del cierre dentro del rango de la propia barra (0 = cierre en el
    # mínimo, 1 = cierre en el máximo).
    safe_range = bar_range.replace(0.0, np.nan)
    close_pos = (close - low) / safe_range

    # Media móvil de volumen de tics reciente.
    vol_ma = volume.rolling(lookback, min_periods=lookback).mean()

    # ATR clásico (true range promediado) usando solo el cierre previo.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(lookback, min_periods=lookback).mean()

    # Punto medio de la barra (usado como objetivo de reversión a la media).
    mid = (high + low) / 2.0

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "range_ma": range_ma,
            "close_pos": close_pos,
            "vol_ma": vol_ma,
            "atr": atr,
            "mid": mid,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, range_mult, vol_mult, max_hold, stop_atr_mult):
    ind = indicators(df, lookback, range_mult, vol_mult, max_hold, stop_atr_mult)

    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    # Condición de entrada: vela de rango extremo, cierre en el cuartil
    # inferior del rango, con pico de volumen de tics.
    raw_entry = (
        (ind["bar_range"] > range_mult * ind["range_ma"])
        & (ind["close_pos"] < 0.25)
        & (volume > vol_mult * ind["vol_ma"])
    )
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_arr = raw_entry.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    mid_arr = ind["mid"].to_numpy()
    atr_arr = ind["atr"].to_numpy()

    entries_arr = entries.to_numpy().copy()
    exits_arr = exits.to_numpy().copy()

    in_position = False
    entry_bar = -1
    target_mid = np.nan
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                in_position = True
                entry_bar = i
                target_mid = mid_arr[i]
                atr_i = atr_arr[i]
                if np.isnan(atr_i):
                    atr_i = 0.0
                stop_level = low_arr[i] - stop_atr_mult * atr_i
                entries_arr[i] = True
        else:
            bars_held = i - entry_bar
            reached_target = close_arr[i] >= target_mid
            hit_stop = close_arr[i] < stop_level
            timed_out = bars_held >= max_hold

            if reached_target or hit_stop or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_bar = -1
                target_mid = np.nan
                stop_level = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits