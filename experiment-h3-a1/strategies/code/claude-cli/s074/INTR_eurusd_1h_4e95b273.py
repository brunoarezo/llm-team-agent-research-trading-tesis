# ESTRATEGIA: Patrón horario del fin de semana en el euro
# Compra del tramo previo al cierre del viernes, condicionada a que la sesión
# del viernes venga cayendo (reducción de riesgo pre fin de semana empuja el
# precio a la baja y el proveedor de liquidez compra barato). Se cierra la
# posición al final de la sesión del viernes (o antes, según hold_bars), sin
# exposición al hueco del fin de semana en ningún caso.

import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre_viernes": (15, 23, "int"),   # hora (0-23) que define el final de la sesión del viernes
    "n_barras_antes": (1, 10, "int"),         # nº de barras antes del cierre semanal para entrar
    "hold_bars": (1, 10, "int"),              # máximo de barras en la posición (tope: cierre del viernes)
    "umbral_ret": (0.0, 0.5, "float"),        # retorno mínimo negativo exigido (en %) de la sesión del viernes
}


def indicators(df, hora_cierre_viernes, n_barras_antes, hold_bars, umbral_ret):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour
    date_key = idx.normalize()  # DatetimeIndex normalizado a medianoche, sirve como clave de día

    # Precio de apertura del día en curso: "first" toma la primera barra del día,
    # que ya está en el pasado respecto a cualquier barra posterior del mismo día.
    day_open = df.groupby(date_key)["open"].transform("first")

    is_friday = pd.Series(dow == 4, index=df.index)
    is_close_hour_window = pd.Series(hour <= hora_cierre_viernes, index=df.index)

    friday_session_return = (df["close"] - day_open) / day_open

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["friday_session_return"] = friday_session_return.where(is_friday)
    out["is_friday"] = is_friday.astype(float)
    out["is_close_hour_window"] = is_close_hour_window.astype(float)
    return out


def generate_signals(df, hora_cierre_viernes, n_barras_antes, hold_bars, umbral_ret):
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour
    date_key = idx.normalize()

    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()

    friday_mask = (dow == 4)
    if not friday_mask.any():
        return entries, exits

    # Un viernes por semana: iteramos sobre las fechas (normalizadas) de viernes únicas.
    friday_dates = pd.unique(date_key[friday_mask])

    for d in friday_dates:
        day_positions = np.where(date_key == d)[0]
        if day_positions.size == 0:
            continue

        day_open_price = open_[day_positions[0]]

        # Barras del viernes dentro de la ventana horaria de cierre (hour <= hora_cierre_viernes)
        hours_in_day = hour[day_positions]
        close_hour_positions = day_positions[hours_in_day <= hora_cierre_viernes]
        if close_hour_positions.size == 0:
            continue

        close_pos = close_hour_positions[-1]  # última barra "cerrable" de la sesión del viernes

        entry_pos = close_pos - n_barras_antes
        if entry_pos < day_positions[0] or entry_pos > close_pos:
            continue  # no hay suficientes barras dentro de la propia sesión del viernes

        entry_close_price = close[entry_pos]
        session_return = (entry_close_price - day_open_price) / day_open_price

        # Condición: la sesión del viernes hasta la barra de entrada (barras ya cerradas)
        # debe venir negativa, es decir, presión vendedora previa al cierre semanal.
        if session_return <= -umbral_ret / 100.0:
            entries.iloc[entry_pos] = True
            exit_pos = min(close_pos, entry_pos + hold_bars)
            exits.iloc[exit_pos] = True

    return entries, exits