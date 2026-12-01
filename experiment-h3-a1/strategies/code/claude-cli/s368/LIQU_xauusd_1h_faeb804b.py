import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hour_thresh": (14, 23, "int"),     # hora (de la barra) a partir de la cual se considera "viernes tardío"
    "atr_period": (5, 30, "int"),       # N barras para el ATR
    "atr_k": (0.8, 3.0, "float"),       # múltiplo de la mediana de ATR para filtrar pánico estructural
    "hold_bars": (1, 12, "int"),        # h: barras tras la reapertura para salida programada
    "stop_mult": (1.0, 4.0, "float"),   # s: múltiplo de ATR de entrada para el stop de volatilidad
}


def indicators(df, hour_thresh, atr_period, atr_k, hold_bars, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_median100 = atr.rolling(100, min_periods=20).median()

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_friday = weekday == 4
    is_window = is_friday & (hour >= hour_thresh)

    day_key = df.index.normalize()
    # "first" dentro del mismo día calendario: usa solo barras iguales o anteriores
    # en el tiempo a la barra actual (la primera barra del día siempre es <= barra actual),
    # por lo tanto no introduce información futura.
    friday_open_of_day = open_.where(is_friday).groupby(day_key).transform("first")
    intraday_ret = close / friday_open_of_day - 1.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_median100"] = atr_median100
    out["intraday_ret"] = intraday_ret
    out["is_window"] = is_window.astype(float)
    return out


def generate_signals(df, hour_thresh, atr_period, atr_k, hold_bars, stop_mult):
    ind = indicators(df, hour_thresh, atr_period, atr_k, hold_bars, stop_mult)

    is_window = ind["is_window"].fillna(0).astype(bool)
    day_key = df.index.normalize()
    # posición de la barra dentro de la ventana de "viernes tardío" del mismo día
    # (cumsum causal: solo depende de barras pasadas del mismo día)
    order_in_window = is_window.groupby(day_key).cumsum()

    entry_cond = (
        is_window
        & (order_in_window == 1)
        & (ind["intraday_ret"] < 0)
        & (ind["atr"] <= atr_k * ind["atr_median100"])
    )
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    cond_vals = entry_cond.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = 0.0
    entry_atr = 0.0

    for i in range(n):
        if not in_position:
            if cond_vals[i] and not np.isnan(atr_vals[i]) and not np.isnan(ind["atr_median100"].iat[i]):
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                entries.iat[i] = True
        else:
            bars_held = i - entry_idx
            stop_hit = close_vals[i] <= entry_price - stop_mult * entry_atr
            time_exit = bars_held >= hold_bars
            if stop_hit or time_exit:
                exits.iat[i] = True
                in_position = False

    return entries, exits