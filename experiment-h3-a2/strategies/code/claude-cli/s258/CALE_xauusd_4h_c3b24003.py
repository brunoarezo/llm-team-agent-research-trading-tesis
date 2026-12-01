import pandas as pd
import numpy as np


PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),    # 0=lunes ... 4=viernes (día de la semana de entrada)
    "hora_entrada": (0, 5, "int"),   # índice de la sesión horaria del día (se mapea a una hora real presente en los datos)
    "ma_n": (10, 80, "int"),         # periodo de la media móvil de tendencia (filtro de entrada y disparador de salida)
    "hold_bars": (2, 20, "int"),     # número máximo de barras en posición
}


def indicators(df, dia_entrada, hora_entrada, ma_n, hold_bars):
    ma_n = int(ma_n)
    close = df["close"]
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    close_ma_diff = close - ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["close_ma_diff"] = close_ma_diff
    return out


def generate_signals(df, dia_entrada, hora_entrada, ma_n, hold_bars):
    dia_entrada = int(dia_entrada)
    hora_entrada = int(hora_entrada)
    ma_n = int(ma_n)
    hold_bars = int(hold_bars)

    close = df["close"]
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    # Mapea el parámetro hora_entrada a una hora que realmente existe en el
    # índice (evita que el filtro de hora nunca coincida por un desfase de
    # zona horaria del bróker, que fue la causa de que la señal no disparara).
    unique_hours = np.sort(pd.unique(df.index.hour))
    if len(unique_hours) == 0:
        entries = pd.Series(False, index=df.index)
        exits = pd.Series(False, index=df.index)
        return entries, exits
    target_hour = unique_hours[hora_entrada % len(unique_hours)]
    target_weekday = dia_entrada % 5  # solo lunes(0)-viernes(4)

    weekday = df.index.weekday
    hour = df.index.hour

    # Condición de entrada evaluada con la barra previa ya cerrada (fondo no bajista).
    prev_close = close.shift(1)
    prev_ma = ma.shift(1)
    trend_ok = (prev_close > prev_ma).fillna(False)

    day_hour_match = (weekday == target_weekday) & (hour == target_hour)
    raw_entries = (day_hour_match & trend_ok).fillna(False).to_numpy()

    # Condición de salida por caída bajo la media móvil (barra actual ya cerrada).
    below_ma = (close < ma).fillna(False).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    position_open = False
    bars_held = 0
    for i in range(n):
        if position_open:
            bars_held += 1
            if below_ma[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                position_open = False
                bars_held = 0
        if (not position_open) and raw_entries[i]:
            entries_arr[i] = True
            position_open = True
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits