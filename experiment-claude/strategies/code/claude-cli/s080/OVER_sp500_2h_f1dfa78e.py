import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_viernes": (14, 23, "int"),   # hora UTC objetivo del viernes, cerca del cierre semanal
    "hora_lunes": (0, 10, "int"),      # hora UTC objetivo del lunes, cerca de la reapertura
    "ma_n": (5, 60, "int"),            # periodo de la media móvil filtro de tendencia
    "hold_max": (5, 60, "int"),        # techo de barras en posición: fuerza el cierre si no llega el lunes objetivo
}


def indicators(df, hora_viernes, hora_lunes, ma_n, hold_max):
    ma = df["close"].rolling(window=ma_n, min_periods=ma_n).mean()
    close_menos_ma = df["close"] - ma

    dow = df.index.dayofweek
    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["close_menos_ma"] = close_menos_ma
    out["dayofweek"] = dow
    out["hour"] = hour
    out["es_viernes_objetivo"] = ((dow == 4) & (hour == hora_viernes)).astype(int)
    out["es_lunes_objetivo"] = ((dow == 0) & (hour == hora_lunes)).astype(int)
    return out


def generate_signals(df, hora_viernes, hora_lunes, ma_n, hold_max):
    n = len(df)
    close = df["close"].values
    ma = df["close"].rolling(window=ma_n, min_periods=ma_n).mean().values

    dow = df.index.dayofweek.values
    hour = df.index.hour.values

    es_viernes = (dow == 4) & (hour == hora_viernes)
    es_lunes = (dow == 0) & (hour == hora_lunes)
    filtro_ma = close > ma  # False cuando ma es NaN (arranque de la serie)

    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1

    # Paso único hacia adelante en el tiempo: en cada barra t solo se usa
    # información conocida hasta t (su propio timestamp y el estado de la
    # posición abierta en barras anteriores), sin mirar datos futuros.
    for t in range(n):
        if not in_position:
            if es_viernes[t] and filtro_ma[t]:
                entradas[t] = True
                in_position = True
                entry_i = t
        else:
            barras_abiertas = t - entry_i
            if es_lunes[t] or barras_abiertas >= hold_max:
                salidas[t] = True
                in_position = False

    entradas = pd.Series(entradas, index=df.index)
    salidas = pd.Series(salidas, index=df.index)
    return entradas, salidas