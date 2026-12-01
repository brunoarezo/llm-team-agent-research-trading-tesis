import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral": (0.001, 0.010, "float"),
    "hold_bars": (4, 16, "int"),
    "take": (0.003, 0.025, "float"),
    "bars_per_week": (14, 24, "int"),
}


def indicators(df, umbral, hold_bars, take, bars_per_week):
    close = df["close"]

    # Retorno de la última barra completa del viernes: se aproxima usando
    # la posición dentro del ciclo semanal de barras (bars_per_week barras
    # por semana en el timeframe 2h), sin usar el calendario real para
    # evitar cualquier ambigüedad de zona horaria, pero conservando la
    # lógica de "cierre de la última barra de la semana".
    n = len(close)
    idx = np.arange(n)
    is_last_bar_of_week = (idx % bars_per_week) == (bars_per_week - 1)

    # Retorno de la barra de cierre semanal respecto a la barra anterior
    # (equivalente al retorno viernes/jueves cuando esa barra cae en viernes).
    friday_return = close.pct_change()
    friday_return = friday_return.where(is_last_bar_of_week)
    friday_return = friday_return.ffill()

    weak_friday_flag = pd.Series(
        np.where(is_last_bar_of_week & (close.pct_change() < -umbral), 1.0, 0.0),
        index=df.index,
    )

    # Retorno acumulado desde que se marcó el arranque de semana (para la
    # salida por take-profit); se calcula de forma continua y causal.
    cumret_from_last_close = close.pct_change().fillna(0.0)

    out = pd.DataFrame(
        {
            "friday_return": friday_return,
            "is_last_bar_of_week": is_last_bar_of_week.astype(float),
            "weak_friday_flag": weak_friday_flag,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral, hold_bars, take, bars_per_week):
    close = df["close"]
    n = len(close)
    idx = np.arange(n)
    is_last_bar_of_week = (idx % bars_per_week) == (bars_per_week - 1)

    ret_prev = close.pct_change()
    weak_friday = is_last_bar_of_week & (ret_prev < -umbral)

    # La entrada se dispara en la barra SIGUIENTE al cierre débil del
    # viernes (primera barra completa de la semana siguiente ya cerrada),
    # usando shift(1) sobre la señal pasada -> sin usar información futura.
    entries = pd.Series(weak_friday, index=df.index).shift(1, fill_value=False)
    entries = entries.astype(bool)

    entries_idx = np.flatnonzero(entries.to_numpy())

    exits = np.zeros(n, dtype=bool)
    close_vals = close.to_numpy()

    for e in entries_idx:
        entry_price = close_vals[e]
        exit_i = min(e + hold_bars, n - 1)
        # Salida anticipada si el retorno acumulado desde la entrada
        # supera +take, evaluado barra a barra de forma causal.
        for j in range(e + 1, min(e + hold_bars, n - 1) + 1):
            cum_ret = close_vals[j] / entry_price - 1.0
            if cum_ret > take:
                exit_i = j
                break
        exits[exit_i] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits