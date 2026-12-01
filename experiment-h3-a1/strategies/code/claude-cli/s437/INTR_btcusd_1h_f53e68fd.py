import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (6, 20, "int"),
    "asia_ret_threshold": (-0.03, -0.001, "float"),
    "hold_bars": (2, 14, "int"),
    "ma_period": (100, 300, "int"),
}


def indicators(df, entry_hour, asia_ret_threshold, hold_bars, ma_period):
    close = df["close"]
    low = df["low"]

    hour = df.index.hour
    date = df.index.normalize()

    # Precio de referencia de apertura del dia (00:00 UTC), propagado hacia
    # adelante solo con informacion ya conocida (ffill, nunca bfill).
    is_day_open = pd.Series(hour == 0, index=df.index)
    day_open_price = close.where(is_day_open).groupby(date).ffill()
    # Para barras del dia anteriores a la 00:00 (no deberia pasar con datos
    # horarios completos), day_open_price quedara NaN -> asia_ret NaN.

    # Retorno acumulado desde la apertura del dia hasta la barra actual.
    asia_ret = close / day_open_price - 1.0

    # Media movil de tendencia de largo plazo (solo pasado).
    sma = close.rolling(window=ma_period, min_periods=ma_period).mean()

    # Minimo del dia previo a la entrada (usando el dia calendario anterior,
    # calculado solo con datos ya cerrados: shift(1) sobre el min diario).
    daily_low = low.groupby(date).min()
    prev_day_low_by_date = daily_low.shift(1)
    prev_day_low = pd.Series(date, index=df.index).map(prev_day_low_by_date)

    out = pd.DataFrame(index=df.index)
    out["asia_ret"] = asia_ret
    out["sma"] = sma
    out["prev_day_low"] = prev_day_low
    out["hour"] = hour
    return out


def generate_signals(df, entry_hour, asia_ret_threshold, hold_bars, ma_period):
    ind = indicators(df, entry_hour, asia_ret_threshold, hold_bars, ma_period)
    close = df["close"]

    is_entry_hour = ind["hour"] == entry_hour
    asia_weak = ind["asia_ret"] < asia_ret_threshold
    above_trend = close > ind["sma"]

    entries = (is_entry_hour & asia_weak & above_trend).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    prev_low_vals = ind["prev_day_low"].to_numpy()

    for i in entry_idx:
        ref_low = prev_low_vals[i]
        time_exit_i = i + hold_bars
        stop_i = None
        end = min(time_exit_i, n - 1)
        # Buscar salida anticipada por ruptura del minimo del dia previo,
        # usando solo barras estrictamente posteriores a la entrada.
        for j in range(i + 1, end + 1):
            if not np.isnan(ref_low) and close_vals[j] < ref_low:
                stop_i = j
                break
        if stop_i is not None:
            exits.iloc[stop_i] = True
        elif time_exit_i < n:
            exits.iloc[time_exit_i] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits