import numpy as np
import pandas as pd

# --- Parámetros libres ---
# n: nº de barras (incluida la actual) sobre el que el mínimo de la barra debe
#    ser el más bajo (gatillo ordinal de "mínimo absorbido").
# h: nº máximo de barras en posición (salida por tiempo).
# g: objetivo de beneficio en puntos básicos sobre el precio de entrada.
PARAM_SPACE = {
    "n": (4, 20, "int"),
    "h": (1, 8, "int"),
    "g": (50.0, 450.0, "float"),
}

# Estructura de sesión conocida a priori (hecho de calendario del bróker para
# msft en 2h: barras en las horas 14, 16, 18, 20 y 22). Es información fija
# del horario de negociación, no se deriva de barras futuras ni de precios.
_FIRST_SESSION_HOUR = 14
_LAST_SESSION_HOUR = 22


def indicators(df, n, h, g):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    hour = pd.Series(df.index.hour, index=df.index)

    # Mínimo móvil de las últimas n barras, incluida la actual. rolling()
    # sin center=True solo mira hacia atrás: no usa información futura.
    roll_min_low = low.rolling(window=n, min_periods=n).min()

    # La barra actual es la que ostenta el mínimo más bajo de la ventana.
    is_lowest = (low == roll_min_low).fillna(False)

    bullish = close > open_

    # Barra "media" de la sesión: ni la primera (14h) ni la última (22h).
    # Se decide solo con la hora de la PROPIA barra (dato ya conocido en el
    # momento de cerrar esa barra), nunca mirando barras posteriores.
    is_entry_hour = hour.ne(_FIRST_SESSION_HOUR) & hour.ne(_LAST_SESSION_HOUR)
    is_last_hour = hour.eq(_LAST_SESSION_HOUR)

    # Valores continuos auxiliares que dependen de g y h (aunque h y g se
    # aplican principalmente en la máquina de estados de generate_signals,
    # se exponen aquí como series continuas para poder auditarlas).
    target_mult = pd.Series(1.0 + (g / 10000.0), index=df.index)
    max_hold_bars = pd.Series(float(h), index=df.index)

    out = pd.DataFrame(
        {
            "roll_min_low": roll_min_low,
            "is_lowest": is_lowest.astype(float),
            "bullish": bullish.astype(float),
            "hour": hour.astype(float),
            "is_entry_hour": is_entry_hour.astype(float),
            "is_last_hour": is_last_hour.astype(float),
            "target_mult": target_mult,
            "max_hold_bars": max_hold_bars,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, h, g):
    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()
    low = df["low"].to_numpy()
    n_bars = len(df)

    ind = indicators(df, n, h, g)
    is_lowest = ind["is_lowest"].to_numpy().astype(bool)
    bullish = ind["bullish"].to_numpy().astype(bool)
    is_entry_hour = ind["is_entry_hour"].to_numpy().astype(bool)
    is_last_hour = ind["is_last_hour"].to_numpy().astype(bool)

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_low = np.nan
    bars_since_entry = 0
    target_mult = 1.0 + (g / 10000.0)

    for i in range(n_bars):
        if not in_position:
            # Entrada: mínimo ordinal de las últimas n barras, vela alcista,
            # y barra ni primera ni última de la sesión (16, 18 o 20).
            if is_lowest[i] and bullish[i] and is_entry_hour[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_low = low[i]
                bars_since_entry = 0
            # Nunca se evalúa salida en la misma barra en que se entra.
            continue

        # Posición abierta: ninguna reentrada posible (bloqueado por el if de
        # arriba). Se evalúan las salidas en orden de prioridad.
        bars_since_entry += 1

        hit_target = close[i] >= entry_price * target_mult
        hit_stop = close[i] < entry_low
        hit_time = bars_since_entry >= h
        hit_session_end = is_last_hour[i]

        if hit_target or hit_stop or hit_time or hit_session_end:
            exits[i] = True
            in_position = False
            entry_price = np.nan
            entry_low = np.nan
            bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s