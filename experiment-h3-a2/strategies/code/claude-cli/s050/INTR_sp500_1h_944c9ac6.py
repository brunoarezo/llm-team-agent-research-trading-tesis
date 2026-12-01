import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bars": (2, 10, "int"),        # nº de barras de la sesión usadas para medir la caída
    "k": (0.5, 3.0, "float"),        # nº de desviaciones típicas que debe superar la caída
    "hold_max": (5, 40, "int"),      # nº máximo de barras que se mantiene la posición overnight
    "close_hour": (18, 22, "int"),   # hora (0-23) de la barra que se considera cierre de sesión
    "reopen_hour": (11, 15, "int"),  # hora (0-23) de la barra que se considera reapertura
}


def indicators(df, n_bars, k, hold_max, close_hour, reopen_hour):
    close = df["close"]

    # Retorno barra a barra: solo usa el cierre actual y el anterior (causal).
    ret1 = close.pct_change()

    # Retorno acumulado de las últimas n_bars barras cerradas (incluida la actual).
    session_ret = ret1.rolling(n_bars).sum()

    # Volatilidad de referencia de los retornos barra a barra sobre las últimas 100 barras cerradas.
    vol = ret1.rolling(100).std()

    # Umbral de pánico (continuo) para comparar con session_ret.
    panic_threshold = -k * vol

    # Hora de cada barra (dato propio de la barra actual, no futuro).
    hour = pd.Series(df.index.hour, index=df.index)

    # Fecha de calendario de cada barra, usada para verificar que las n_bars
    # pertenecen todas al mismo día de sesión (sin cruzar el hueco nocturno anterior).
    day = pd.Series(df.index.normalize(), index=df.index)
    day_n_bars_ago = day.shift(n_bars - 1)
    same_session = (day == day_n_bars_ago).astype(float)

    is_close_bar = (hour == close_hour).astype(float)
    is_reopen_bar = (hour >= reopen_hour).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret1
    out["session_ret"] = session_ret
    out["vol"] = vol
    out["panic_threshold"] = panic_threshold
    out["hour"] = hour.astype(float)
    out["same_session"] = same_session
    out["is_close_bar"] = is_close_bar
    out["is_reopen_bar"] = is_reopen_bar
    return out


def generate_signals(df, n_bars, k, hold_max, close_hour, reopen_hour):
    ind = indicators(df, n_bars, k, hold_max, close_hour, reopen_hour)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    session_ret = ind["session_ret"].to_numpy()
    vol = ind["vol"].to_numpy()
    same_session = ind["same_session"].to_numpy()
    is_close_bar = ind["is_close_bar"].to_numpy()
    hour = ind["hour"].to_numpy()
    dates = df.index.normalize().to_numpy()

    min_history = max(100, n_bars)

    in_position = False
    entry_date = None
    bars_held = 0

    for t in range(n):
        if not in_position:
            if t < min_history:
                continue
            if not is_close_bar[t] or not same_session[t]:
                continue
            if np.isnan(session_ret[t]) or np.isnan(vol[t]) or vol[t] == 0:
                continue
            panic_signal = session_ret[t] < (-k * vol[t])
            if panic_signal:
                entries[t] = True
                in_position = True
                entry_date = dates[t]
                bars_held = 0
        else:
            bars_held += 1
            reopened = (dates[t] > entry_date) and (hour[t] >= reopen_hour)
            if reopened or bars_held >= hold_max:
                exits[t] = True
                in_position = False
                entry_date = None
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits