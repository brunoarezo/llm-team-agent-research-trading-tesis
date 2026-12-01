import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 40, "int"),          # periodo de la SMA / banda inferior
    "k": (1.0, 3.5, "float"),      # multiplicador de desviacion estandar para la banda inferior
    "vol_k": (1.0, 3.0, "float"),  # multiplicador de ATR para calificar la barra de panico
    "atr_period": (5, 30, "int"),  # periodo del ATR
    "hold_max": (5, 60, "int"),    # barras maximas en posicion
}


def indicators(df, n, k, vol_k, atr_period, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    sma = close.rolling(n).mean()
    std = close.rolling(n).std()
    lower_band = sma - k * std

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    bar_range = high - low
    midpoint = (high + low) / 2.0

    dist_to_lower_band = close - lower_band          # negativo cuando cierra bajo la banda
    range_over_atr = bar_range / atr                 # cuan "grande" es la barra vs ATR
    close_minus_mid = close - midpoint                # positivo si cierra sobre su propio punto medio

    out = pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "lower_band": lower_band,
            "atr": atr,
            "bar_range": bar_range,
            "midpoint": midpoint,
            "dist_to_lower_band": dist_to_lower_band,
            "range_over_atr": range_over_atr,
            "close_minus_mid": close_minus_mid,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, k, vol_k, atr_period, hold_max):
    ind = indicators(df, n, k, vol_k, atr_period, hold_max)

    close = df["close"]
    low = df["low"]
    high = df["high"]

    lower_band = ind["lower_band"]
    atr = ind["atr"]
    bar_range = ind["bar_range"]
    midpoint = ind["midpoint"]
    sma = ind["sma"]

    # Condiciones evaluadas sobre barras ya cerradas.
    # Barra de panico = barra anterior (i-1): cerro bajo la banda inferior
    # y su rango superó vol_k veces el ATR (en ese mismo momento, sin mirar al futuro).
    panic_below_band = close.shift(1) < lower_band.shift(1)
    panic_big_range = bar_range.shift(1) > (vol_k * atr.shift(1))
    panic_condition = panic_below_band & panic_big_range

    # Barra de confirmacion = barra actual (i), ya cerrada: rango menor que el
    # de la barra de panico y cierre por encima de su propio punto medio.
    confirm_smaller_range = bar_range < bar_range.shift(1)
    confirm_close_above_mid = close > midpoint

    entry_condition = (
        panic_condition & confirm_smaller_range & confirm_close_above_mid
    ).fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_i = -1
    panic_low = np.nan

    entry_cond_arr = entry_condition.values
    close_arr = close.values
    low_arr = low.values
    sma_arr = sma.values

    for i in range(1, n_bars):
        if not in_position:
            if entry_cond_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                panic_low = low_arr[i - 1]
        else:
            bars_held = i - entry_i
            exit_now = False

            if not math.isnan(sma_arr[i]) and close_arr[i] > sma_arr[i]:
                exit_now = True
            elif not math.isnan(panic_low) and close_arr[i] < panic_low:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                panic_low = np.nan

    return entries, exits