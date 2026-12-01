import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "or_bars": (1, 4, "int"),            # nº de barras de 15min que forman el rango de apertura
    "vol_mult": (1.0, 2.0, "float"),     # múltiplo de volumen medio exigido para confirmar la ruptura
    "vol_lookback": (10, 40, "int"),     # nº de barras previas usadas para la media de volumen
    "target_mult": (0.5, 3.0, "float"),  # múltiplo de la amplitud del rango de apertura usado como objetivo
    "max_entry_hour": (10, 15, "int"),   # hora (CET) a partir de la cual ya no se permiten nuevas entradas
}


def indicators(df, or_bars, vol_mult, vol_lookback, target_mult, max_entry_hour):
    """
    Calcula, para cada barra, el rango de apertura acumulado hasta esa barra
    (causal: mientras el rango no está completo usa el máximo/mínimo
    expandido de la sesión en curso; una vez completado queda fijo para el
    resto del día) y el volumen medio de las barras previas.
    """
    dates = df.index.normalize()
    grp = df.groupby(dates)

    bar_pos = grp.cumcount() + 1                 # posición de la barra dentro de su sesión (1, 2, 3, ...)
    cm_high = grp["high"].cummax()                # máximo expandido intradía (causal)
    cm_low = grp["low"].cummin()                  # mínimo expandido intradía (causal)

    at_k = bar_pos == or_bars
    or_high_k = cm_high.where(at_k).groupby(dates).ffill()
    or_low_k = cm_low.where(at_k).groupby(dates).ffill()

    # Mientras el rango de apertura no está completo (bar_pos <= or_bars) se usa
    # el máximo/mínimo acumulado hasta la barra actual; una vez completado
    # (bar_pos > or_bars) se congela en el valor conocido desde la barra or_bars.
    or_high = cm_high.where(bar_pos <= or_bars, or_high_k)
    or_low = cm_low.where(bar_pos <= or_bars, or_low_k)
    or_range = or_high - or_low

    avg_volume = df["volume"].shift(1).rolling(window=vol_lookback, min_periods=vol_lookback).mean()
    vol_ratio = df["volume"] / avg_volume

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_range"] = or_range
    out["avg_volume"] = avg_volume
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, or_bars, vol_mult, vol_lookback, target_mult, max_entry_hour):
    ind = indicators(df, or_bars, vol_mult, vol_lookback, target_mult, max_entry_hour)

    n = len(df)
    dates = df.index.normalize().values
    close = df["close"].to_numpy(dtype=float)
    volume = df["volume"].to_numpy(dtype=float)
    hours = df.index.hour.to_numpy()
    minutes = df.index.minute.to_numpy()

    bar_pos = ind["bar_pos"].to_numpy()
    or_high = ind["or_high"].to_numpy(dtype=float)
    or_low = ind["or_low"].to_numpy(dtype=float)
    or_range = ind["or_range"].to_numpy(dtype=float)
    avg_volume = ind["avg_volume"].to_numpy(dtype=float)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entered_today = False
    target_price = np.nan
    current_day = None

    for i in range(n):
        day = dates[i]
        if day != current_day:
            current_day = day
            entered_today = False  # nuevo día de sesión: se vuelve a permitir una entrada

        # cierre de la sesión de contado (17:30 CET) o cualquier hora posterior presente en los datos
        session_close = (hours[i] == 17 and minutes[i] >= 30) or (hours[i] > 17)

        if in_position:
            failed_breakout = (not np.isnan(or_low[i])) and (close[i] < or_low[i])
            hit_target = (not np.isnan(target_price)) and (close[i] >= target_price)
            if failed_breakout or hit_target or session_close:
                exits[i] = True
                in_position = False
                target_price = np.nan
            continue

        if entered_today:
            continue
        if bar_pos[i] <= or_bars:
            continue  # el rango de apertura todavía no está formado
        if hours[i] >= max_entry_hour:
            continue  # ya pasó la hora límite de entrada
        if np.isnan(or_high[i]) or np.isnan(avg_volume[i]) or np.isnan(or_range[i]):
            continue
        if close[i] <= or_high[i]:
            continue
        if volume[i] <= vol_mult * avg_volume[i]:
            continue

        # ruptura confirmada: entrada larga en el cierre de esta barra
        entries[i] = True
        entered_today = True
        in_position = True
        target_price = close[i] + target_mult * or_range[i]

        if session_close:
            # caso límite: la propia barra de entrada coincide con el cierre de sesión
            exits[i] = True
            in_position = False
            target_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits