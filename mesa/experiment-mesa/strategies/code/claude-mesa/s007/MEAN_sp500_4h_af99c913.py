import numpy as np
import pandas as pd
import math

# PARAM_SPACE:
#   q_night: cuantil (fraccion) sobre las apariciones previas del tramo nocturno
#   w_q: numero de apariciones previas del tramo nocturno usadas para el rango percentil
#   stop_atr: multiplicador de ATR(12) para el stop protector
PARAM_SPACE = {
    "q_night": (0.05, 0.45, "float"),
    "w_q": (60, 400, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, q_night, w_q, stop_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    hour = df.index.hour

    is_night_bar = (hour == 8)

    # Deriva nocturna: close(08:00) / close(20:00 de la jornada previa) - 1
    # En una grilla regular de 4h, la barra de 20:00 previa queda 3 posiciones atras.
    close_prev20 = close.shift(3)
    open_prev16 = open_.shift(4)

    D_noche_full = close / close_prev20 - 1.0
    R_usa_full = close_prev20 / open_prev16 - 1.0

    D_noche = D_noche_full.where(is_night_bar)
    R_usa = R_usa_full.where(is_night_bar)

    # Rango percentil de D_noche sobre sus w_q apariciones previas (solo en barras 08:00),
    # sin usar el valor de hoy dentro de la ventana de comparacion.
    D_sub = D_noche.dropna()

    def _rank_func(x):
        # x tiene longitud w_q+1: los w_q anteriores + el valor actual (ultimo elemento)
        return float(np.mean(x[:-1] < x[-1]))

    if len(D_sub) > 0:
        rank_vals = D_sub.rolling(window=w_q + 1, min_periods=w_q + 1).apply(
            _rank_func, raw=True
        )
    else:
        rank_vals = D_sub.copy()

    rank_D_full = pd.Series(np.nan, index=df.index)
    if len(rank_vals) > 0:
        rank_D_full.loc[rank_vals.index] = rank_vals.to_numpy()

    # ATR de ventana constante 12
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=12, min_periods=12).mean()

    out = pd.DataFrame(index=df.index)
    out["D_noche"] = D_noche
    out["rank_D"] = rank_D_full
    out["R_usa"] = R_usa
    out["atr"] = atr
    return out


def generate_signals(df, q_night, w_q, stop_atr):
    ind = indicators(df, q_night, w_q, stop_atr)

    hour_arr = df.index.hour.to_numpy()
    open_arr = df["open"].to_numpy(dtype=float)
    low_arr = df["low"].to_numpy(dtype=float)

    rank_D = ind["rank_D"].to_numpy(dtype=float)
    R_usa = ind["R_usa"].to_numpy(dtype=float)
    atr = ind["atr"].to_numpy(dtype=float)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = 0.0
    bars_held = 0

    for i in range(n):
        h = hour_arr[i]

        # 1) Gestion de una posicion abierta en iteraciones previas: stop o salida programada
        if in_position:
            bars_held += 1
            if low_arr[i] <= stop_level:
                exits_arr[i] = True
                in_position = False
            elif bars_held >= 2:
                exits_arr[i] = True
                in_position = False

        # 2) Posible nueva entrada: solo en la barra de las 12:00, usando la condicion
        #    calculada en la barra de las 08:00 inmediatamente anterior (sin look-ahead)
        if (not in_position) and h == 12 and i >= 1 and hour_arr[i - 1] == 8:
            r = rank_D[i - 1]
            ru = R_usa[i - 1]
            a = atr[i - 1]
            if (
                not math.isnan(r)
                and not math.isnan(ru)
                and not math.isnan(a)
                and r <= q_night
                and ru > 0.0
            ):
                entries_arr[i] = True
                in_position = True
                entry_price = open_arr[i]
                stop_level = entry_price - stop_atr * a
                bars_held = 0
                # el stop tambien puede tocarse dentro de la propia barra de entrada (12:00)
                if low_arr[i] <= stop_level:
                    exits_arr[i] = True
                    in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits