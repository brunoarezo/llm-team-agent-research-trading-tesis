import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_mult": (1.5, 3.0, "float"),
    "hold_bars": (2, 9, "int"),
}


def indicators(df, range_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango = high - low

    # Medianas de las 100 barras previas ya cerradas (excluye la barra actual)
    med_rango = rango.shift(1).rolling(window=100, min_periods=100).median()
    med_vol = volume.shift(1).rolling(window=100, min_periods=100).median()

    # Posicion del cierre dentro del rango de la barra [0,1]
    rango_seguro = rango.replace(0, np.nan)
    pos_cierre = (close - low) / rango_seguro

    cond_rango = rango >= (range_mult * med_rango)
    cond_cierre = close >= (low + 0.75 * rango)
    cond_vol = volume >= (1.5 * med_vol)
    cond_verde = close > open_

    ignicion = cond_rango & cond_cierre & cond_vol & cond_verde

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["med_rango"] = med_rango
    out["ratio_rango"] = rango / med_rango
    out["pos_cierre"] = pos_cierre
    out["med_vol"] = med_vol
    out["ratio_vol"] = volume / med_vol
    out["ignicion"] = ignicion.astype(bool)
    return out


def generate_signals(df, range_mult, hold_bars):
    ind = indicators(df, range_mult, hold_bars)
    n = len(df)
    index = df.index

    ignicion = ind["ignicion"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    # Identifica barras "00:00" del broker (no operables como barra de ignicion
    # ni de entrada/salida efectiva): se usa la hora del indice si esta disponible.
    try:
        hours = index.hour
        es_medianoche = (hours == 0)
    except Exception:
        es_medianoche = np.zeros(n, dtype=bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_low = np.full(n, np.nan)  # low de la barra de ignicion, para el stop
    i = 0
    in_position = False
    bars_held = 0
    stop_low = np.nan
    entry_idx = -1

    while i < n:
        if not in_position:
            if ignicion[i]:
                ignicion_close = close[i]
                ignicion_low = low[i]
                entry_bar = i

                if es_medianoche[i]:
                    # Diferir entrada al cierre de la barra de 02:00 (siguiente barra),
                    # solo si su cierre sigue por encima del cierre de la barra de ignicion.
                    if i + 1 < n:
                        if close[i + 1] > ignicion_close:
                            entries[i + 1] = True
                            in_position = True
                            bars_held = 0
                            stop_low = ignicion_low
                            entry_idx = i + 1
                            i += 1
                        # si no se cumple la condicion, no hay entrada
                else:
                    entries[i] = True
                    in_position = True
                    bars_held = 0
                    stop_low = ignicion_low
                    entry_idx = i
            i += 1
        else:
            # barra siguiente a la de entrada en adelante: evaluar salida
            bars_held += 1
            stop_trigger = close[i] < stop_low
            time_trigger = bars_held >= hold_bars

            if stop_trigger or time_trigger:
                if es_medianoche[i]:
                    # Diferir salida al cierre de la barra de 02:00
                    if i + 1 < n:
                        exits[i + 1] = True
                        in_position = False
                        i += 1
                    else:
                        # no hay barra siguiente, se fuerza la salida aqui
                        exits[i] = True
                        in_position = False
                else:
                    exits[i] = True
                    in_position = False
            i += 1

    entries_s = pd.Series(entries, index=index)
    exits_s = pd.Series(exits, index=index)
    return entries_s, exits_s