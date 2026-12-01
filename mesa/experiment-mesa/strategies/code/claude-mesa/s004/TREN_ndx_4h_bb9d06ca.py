import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "squeeze_k": (6, 40, "int"),
    "trend_win": (40, 320, "int"),
    "exp_mult": (1.5, 4.0, "float"),
    "hold_max": (30, 160, "int"),
}


def indicators(df, squeeze_k, trend_win, exp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low

    min_range_k = bar_range.rolling(squeeze_k, min_periods=squeeze_k).min()
    is_narrowest = (bar_range <= min_range_k)

    vol_median_50 = volume.rolling(50, min_periods=50).median()
    low_volume = volume < vol_median_50

    close_trend = close > close.shift(trend_win)

    range_median_50 = bar_range.rolling(50, min_periods=50).median()

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["min_range_k"] = min_range_k
    out["is_narrowest"] = is_narrowest.astype(float)
    out["vol_median_50"] = vol_median_50
    out["low_volume"] = low_volume.astype(float)
    out["close_trend_ref"] = close.shift(trend_win)
    out["close_trend"] = close_trend.astype(float)
    out["range_median_50"] = range_median_50
    out["expansion_threshold"] = exp_mult * range_median_50

    return out


def generate_signals(df, squeeze_k, trend_win, exp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    idx = df.index
    n = len(df)

    bar_range = high - low
    min_range_k = bar_range.rolling(squeeze_k, min_periods=squeeze_k).min()
    is_narrowest = bar_range <= min_range_k

    vol_median_50 = volume.rolling(50, min_periods=50).median()
    low_volume = volume < vol_median_50

    close_trend = close > close.shift(trend_win)

    range_median_50 = bar_range.rolling(50, min_periods=50).median()

    # hora de la barra: excluir las de 00:00
    try:
        hour_ok = idx.hour != 0
        hour_ok = pd.Series(hour_ok, index=idx)
    except Exception:
        hour_ok = pd.Series(True, index=idx)

    entry_condition = is_narrowest & low_volume & close_trend & hour_ok
    entry_condition = entry_condition.fillna(False)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    high_arr = high.values
    low_arr = low.values
    close_arr = close.values
    range_arr = bar_range.values
    range_med_arr = range_median_50.values
    entry_cond_arr = entry_condition.values

    try:
        hour_arr = idx.hour.values
    except Exception:
        hour_arr = np.zeros(n, dtype=int)

    in_position = False
    entry_i = -1
    stop_level = np.nan
    expansion_threshold = np.nan
    entry_price = np.nan

    i = 0
    while i < n:
        if not in_position:
            if entry_cond_arr[i]:
                in_position = True
                entry_i = i
                entry_price = close_arr[i]
                stop_level = low_arr[i]
                med_ref = range_med_arr[i]
                if np.isnan(med_ref):
                    # sin referencia valida, no se puede fijar objetivo; se descarta la entrada
                    in_position = False
                    i += 1
                    continue
                expansion_threshold = exp_mult * med_ref
                entries.iloc[i] = True
        else:
            bars_held = i - entry_i
            should_exit = False

            # (a) STOP: cierre por debajo del minimo de la barra de entrada
            if close_arr[i] < stop_level:
                should_exit = True
            # (b) OBJETIVO: rango >= umbral y cierre > precio de entrada
            elif (range_arr[i] >= expansion_threshold) and (close_arr[i] > entry_price):
                should_exit = True
            # (c) TOPE TEMPORAL
            elif bars_held >= hold_max:
                should_exit = True

            if should_exit:
                exit_i = i
                # si la barra de cierre es de las 00:00, mover a la siguiente barra
                if hour_arr[exit_i] == 0 and exit_i + 1 < n:
                    exit_i = exit_i + 1
                if exit_i < n:
                    exits.iloc[exit_i] = True
                in_position = False
                entry_i = -1
                stop_level = np.nan
                expansion_threshold = np.nan
                entry_price = np.nan
                i = exit_i
        i += 1

    # si queda posicion abierta al final de la serie, cerrar en la ultima barra
    if in_position and entry_i >= 0:
        exits.iloc[n - 1] = True

    return entries, exits