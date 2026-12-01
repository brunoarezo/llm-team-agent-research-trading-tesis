import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_back": (2, 5, "int"),
    "rr": (0.5, 3.5, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, k_back, rr, hold_max):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    # Minimo estricto previo: min(low[t-k_back .. t-1]), usando solo barras cerradas anteriores a t
    suelo = low.shift(1).rolling(window=k_back, min_periods=k_back).min()

    # Secuencia de minimos descendentes: low[t-i] < low[t-i-1] para i = 1..k_back
    desc_ok = pd.Series(True, index=df.index)
    for i in range(1, k_back + 1):
        comp = low.shift(i) < low.shift(i + 1)
        desc_ok = desc_ok & comp.fillna(False)

    # Recuperacion contable: close[t] > high[t-1]
    recuperacion = close > high.shift(1)

    # Riesgo estructural D = entrada (close) - suelo
    D = close - suelo

    # Hora del broker (si el indice tiene info horaria)
    try:
        hour = df.index.hour
    except AttributeError:
        hour = pd.Series(0, index=df.index)
    es_medianoche = pd.Series(hour == 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["suelo"] = suelo
    out["desc_ok"] = desc_ok
    out["recuperacion"] = recuperacion
    out["D"] = D
    out["es_medianoche"] = es_medianoche
    return out


def generate_signals(df, k_back, rr, hold_max):
    close = df["close"]
    ind = indicators(df, k_back, rr, hold_max)

    suelo = ind["suelo"]
    desc_ok = ind["desc_ok"]
    recuperacion = ind["recuperacion"]
    D = ind["D"]
    es_medianoche = ind["es_medianoche"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    cond_base = (desc_ok & recuperacion & (D > 0)).values
    suelo_vals = suelo.values
    close_vals = close.values
    D_vals = D.values

    in_position = False
    entry_price = np.nan
    entry_suelo = np.nan
    entry_D = np.nan
    bars_in_pos = 0
    pending_exit = False  # salida disparada en barra de medianoche, pendiente de ejecutar a las 04:00

    for t in range(n):
        if not in_position:
            if cond_base[t]:
                if es_medianoche[t]:
                    # posponer entrada: solo se ejecuta si la SIGUIENTE barra (04:00)
                    # vuelve a cumplir close > high de la barra inmediatamente anterior a ella.
                    if t + 1 < n and cond_base[t + 1] and not es_medianoche[t + 1]:
                        entries[t + 1] = True
                        in_position = True
                        entry_price = close_vals[t + 1]
                        entry_suelo = suelo_vals[t + 1]
                        entry_D = D_vals[t + 1]
                        bars_in_pos = 0
                    # si no se repite la condicion, la senal se descarta
                else:
                    entries[t] = True
                    in_position = True
                    entry_price = close_vals[t]
                    entry_suelo = suelo_vals[t]
                    entry_D = D_vals[t]
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            c = close_vals[t]

            invalidacion = c <= entry_suelo
            objetivo = c >= entry_price + rr * entry_D
            tiempo = bars_in_pos >= hold_max

            disparo = invalidacion or objetivo or tiempo

            if disparo:
                if es_medianoche[t]:
                    # diferir la salida al cierre de la barra de las 04:00 (siguiente barra)
                    if t + 1 < n:
                        exits[t + 1] = True
                    else:
                        exits[t] = True
                    in_position = False
                    entry_price = np.nan
                    entry_suelo = np.nan
                    entry_D = np.nan
                    bars_in_pos = 0
                else:
                    exits[t] = True
                    in_position = False
                    entry_price = np.nan
                    entry_suelo = np.nan
                    entry_D = np.nan
                    bars_in_pos = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s