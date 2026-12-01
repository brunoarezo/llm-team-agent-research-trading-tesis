import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (18, 23, "int"),
    "hora_salida": (10, 16, "int"),
    "sma_n": (100, 300, "int"),
    "atr_n": (10, 30, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, hora_cierre, hora_salida, sma_n, atr_n, stop_atr):
    """
    Devuelve los valores continuos intermedios usados por la estrategia:
      - sma: media móvil simple de sma_n barras sobre el cierre (filtro de régimen).
      - atr: rango verdadero medio de atr_n barras (para el stop de riesgo).
    Todo calculado con ventanas trailing (sin centrar, sin mirar al futuro).
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    prev_close = close.shift(1)  # dato pasado, no futuro
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    return out


def generate_signals(df, hora_cierre, hora_salida, sma_n, atr_n, stop_atr):
    """
    Entrada: primera barra de cada día natural cuyo timestamp tenga hora >=
    hora_cierre, siempre que el cierre esté por encima de la SMA(sma_n)
    (filtro de régimen: solo se cobra la prima nocturna si la deriva
    estructural alcista sigue vigente).

    Salida: la barra cuya hora coincide con hora_salida (reapertura de
    referencia), o antes si el precio perfora entrada - stop_atr*ATR(atr_n)
    durante la tenencia (único corte de riesgo).

    Un único trade abierto a la vez, gestionado secuencialmente bar a bar
    usando solo información disponible hasta la barra actual.
    """
    ind = indicators(df, hora_cierre, hora_salida, sma_n, atr_n, stop_atr)
    sma = ind["sma"]
    atr = ind["atr"]

    close = df["close"]
    low = df["low"]

    idx = df.index
    hours = pd.Series(idx.hour, index=idx)

    cond_hour = hours >= hora_cierre
    prev_cond = cond_hour.shift(1).fillna(False)

    day = pd.Series(idx.floor("D"), index=idx)
    day_prev = day.shift(1)
    day_changed = day != day_prev

    # primera barra del día con hora >= hora_cierre
    entry_window = (cond_hour & (day_changed | (~prev_cond))).fillna(False)

    # barra de salida por reloj (reapertura de referencia)
    clock_exit = (hours == hora_salida).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    stop_level = None

    close_vals = close.values
    low_vals = low.values
    sma_vals = sma.values
    atr_vals = atr.values
    entry_window_vals = entry_window.values
    clock_exit_vals = clock_exit.values

    for i in range(n):
        if in_position:
            # corte de riesgo: perforación del stop basado en ATR
            if stop_level is not None and low_vals[i] < stop_level:
                exits.iloc[i] = True
                in_position = False
                stop_level = None
                continue
            # salida por reloj (reapertura de referencia)
            if clock_exit_vals[i]:
                exits.iloc[i] = True
                in_position = False
                stop_level = None
                continue
        else:
            if entry_window_vals[i]:
                sma_i = sma_vals[i]
                atr_i = atr_vals[i]
                if not math.isnan(sma_i) and not math.isnan(atr_i):
                    if close_vals[i] > sma_i:
                        entries.iloc[i] = True
                        in_position = True
                        entry_price = close_vals[i]
                        stop_level = entry_price - stop_atr * atr_i

    return entries, exits