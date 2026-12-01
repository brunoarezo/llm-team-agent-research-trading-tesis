import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_canal": (5, 30, "int"),
    "pos_min": (0.3, 0.9, "float"),
    "salida_barras": (1, 6, "int"),
}


def indicators(df, n_canal, pos_min, salida_barras):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = df.index.hour
    operable = pd.Series(hour != 0, index=df.index)

    # pos_cierre: posicion del cierre dentro del rango de la propia barra
    rng = high - low
    pos_cierre = (close - low) / rng.replace(0, np.nan)
    pos_cierre = pos_cierre.fillna(0.5)

    # nivel: maximo de los cierres de las n_canal barras OPERABLES previas
    # (se excluye la barra de hora 0 de ambas patas: anclaje y senal)
    close_operable = close.where(operable)
    close_operable_sub = close_operable.dropna()
    nivel_sub = (
        close_operable_sub.rolling(window=n_canal, min_periods=n_canal)
        .max()
        .shift(1)  # excluye la barra actual: solo barras operables PREVIAS
    )
    nivel = nivel_sub.reindex(df.index)

    out = pd.DataFrame(index=df.index)
    out["nivel"] = nivel
    out["pos_cierre"] = pos_cierre
    out["operable"] = operable.astype(float)
    return out


def generate_signals(df, n_canal, pos_min, salida_barras):
    ind = indicators(df, n_canal, pos_min, salida_barras)
    nivel = ind["nivel"].to_numpy()
    pos_cierre = ind["pos_cierre"].to_numpy()
    operable = ind["operable"].to_numpy().astype(bool)
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position_open = False
    entry_level = np.nan
    bars_since_entry = 0

    for t in range(n):
        exited_this_bar = False

        if position_open:
            if operable[t]:
                # la barra de hora 0 nunca cuenta, nunca es barra de salida
                bars_since_entry += 1
                if close[t] < entry_level:
                    # salida anticipada: el nivel de la barra de senal fue perdido
                    exits[t] = True
                    position_open = False
                    exited_this_bar = True
                elif bars_since_entry >= salida_barras:
                    # salida por tiempo, contando solo barras operables
                    exits[t] = True
                    position_open = False
                    exited_this_bar = True
            # si la barra no es operable (hora 0): no cuenta, no puede ser salida,
            # el conteo se difiere al cierre de la siguiente barra operable

        if (not position_open) and (not exited_this_bar) and operable[t]:
            lvl = nivel[t]
            if (
                not np.isnan(lvl)
                and close[t] > lvl
                and pos_cierre[t] >= pos_min
            ):
                entries[t] = True
                position_open = True
                entry_level = lvl
                bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s