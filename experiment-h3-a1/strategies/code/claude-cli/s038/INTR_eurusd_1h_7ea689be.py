import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (8, 18, "int"),        # hora (en el índice) de inicio del solapamiento Londres-NY
    "dur_solape": (2, 6, "int"),       # duración de la ventana de solapamiento, en barras/horas
    "k_umbral": (0.2, 3.0, "float"),   # múltiplo del rango medio exigido al arrastre matinal
    "n_atr": (5, 30, "int"),           # nº de barras para el rango medio de referencia
    "hold_bars": (1, 8, "int"),        # nº de barras máximo que se mantiene la posición
}


def indicators(df, hora_ini, dur_solape, k_umbral, n_atr, hold_bars):
    hour = df.index.hour
    date = df.index.date

    date_s = pd.Series(date, index=df.index)

    # Apertura del día (primera barra de cada fecha): valor fijo, no usa datos futuros.
    day_open = df["open"].groupby(date_s).transform("first")

    # Cierre de la sesión europea "ya cerrada": última barra con hour < hora_ini,
    # propagado hacia adelante solo dentro del mismo día (ffill no mira al futuro).
    morning_hour_mask = hour < hora_ini
    morning_close_raw = df["close"].where(morning_hour_mask)
    morning_close = morning_close_raw.groupby(date_s).ffill()

    # Arrastre direccional acumulado de la mañana europea (en precio, no en %).
    morning_move = morning_close - day_open
    morning_return = morning_move / day_open

    # Rango medio de referencia, calculado solo con barras estrictamente anteriores.
    bar_range = df["high"] - df["low"]
    avg_range = bar_range.rolling(n_atr, min_periods=n_atr).mean().shift(1)

    threshold = k_umbral * avg_range

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["morning_close"] = morning_close
    out["morning_move"] = morning_move
    out["morning_return"] = morning_return
    out["avg_range"] = avg_range
    out["threshold"] = threshold
    return out


def generate_signals(df, hora_ini, dur_solape, k_umbral, n_atr, hold_bars):
    ind = indicators(df, hora_ini, dur_solape, k_umbral, n_atr, hold_bars)

    hour = np.asarray(df.index.hour)
    dates = np.asarray(df.index.date)
    n = len(df)

    is_entry_hour = hour == hora_ini
    cond = (ind["morning_move"] > 0) & (ind["morning_move"] > ind["threshold"])
    cond = cond.fillna(False).to_numpy()

    entries_mask = is_entry_hour & cond
    entries = pd.Series(entries_mask, index=df.index)

    exits = pd.Series(False, index=df.index)

    window_end_hour = hora_ini + dur_solape
    entry_positions = np.where(entries_mask)[0]

    exit_positions = set()
    for pos in entry_positions:
        entry_date = dates[pos]
        same_day_positions = np.where(dates == entry_date)[0]
        day_hours = hour[same_day_positions]

        in_window = same_day_positions[
            (day_hours >= hora_ini) & (day_hours < window_end_hour)
        ]
        if len(in_window) > 0:
            window_end_pos = in_window[-1]
        else:
            window_end_pos = pos

        hold_end_pos = pos + hold_bars
        exit_pos = min(hold_end_pos, window_end_pos, n - 1)
        exit_positions.add(exit_pos)

    if exit_positions:
        exits.iloc[sorted(exit_positions)] = True

    return entries, exits