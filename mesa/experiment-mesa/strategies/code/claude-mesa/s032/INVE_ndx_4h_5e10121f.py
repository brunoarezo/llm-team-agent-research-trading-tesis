import pandas as pd
import numpy as np

PARAM_SPACE = {
    "f": (0.2, 2.0, "float"),
    "hold_max": (2, 8, "int"),
}

# Constante de tesis (no es parámetro libre): las tres barras nocturnas
# (horas 4, 8 y 12) deben estar en rojo para disparar la entrada.
D_MIN = 3


def indicators(df, f, hold_max):
    close = df["close"]
    open_ = df["open"]

    hour = pd.Series(df.index.hour, index=df.index)
    day = pd.Series(df.index.normalize(), index=df.index)

    is_red = (close < open_).astype(float)

    # Flags por bloque (4, 8, 12), propagados hacia adelante SOLO dentro de
    # la misma jornada: cada valor queda fijo desde que ocurre su barra
    # hasta el final del día, sin usar información del futuro.
    b4 = is_red.where(hour == 4).groupby(day).ffill()
    b8 = is_red.where(hour == 8).groupby(day).ffill()
    b12 = is_red.where(hour == 12).groupby(day).ffill()

    close4 = close.where(hour == 4).groupby(day).ffill()
    close8 = close.where(hour == 8).groupby(day).ffill()
    close12 = close.where(hour == 12).groupby(day).ffill()

    d = b4.fillna(0) + b8.fillna(0) + b12.fillna(0)
    ref = (close4 + close8 + close12) / 3.0

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["b4"] = b4
    out["b8"] = b8
    out["b12"] = b12
    out["d"] = d
    out["ref"] = ref
    # Componente continuo que muestra cómo f gradúa la distancia hasta el
    # objetivo respecto del precio de referencia nocturno.
    out["target_gap"] = f * (ref - close)

    return out


def generate_signals(df, f, hold_max):
    ind = indicators(df, f, hold_max)

    hour = ind["hour"].values
    d = ind["d"].values
    ref = ind["ref"].values
    close = df["close"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target = np.nan
    triggered = False

    for i in range(n):
        if not in_position:
            # Decisión y ejecución al cierre de la barra de hora 12, cuando
            # las tres barras nocturnas están en rojo (d == D_MIN == 3).
            if hour[i] == 12 and d[i] == D_MIN:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
                target = entry_price + f * (ref[i] - entry_price)
                triggered = False
        else:
            bars_held = i - entry_idx
            if not triggered:
                if close[i] >= target or bars_held >= hold_max:
                    triggered = True
            # Solo se ejecuta la salida en una barra OPERABLE (hora != 0);
            # si la condición se cumplió en una barra de hora 0, el cierre
            # queda pendiente hasta la siguiente barra operable.
            if triggered and hour[i] != 0:
                exits[i] = True
                in_position = False
                triggered = False
                entry_idx = -1
                entry_price = np.nan
                target = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits