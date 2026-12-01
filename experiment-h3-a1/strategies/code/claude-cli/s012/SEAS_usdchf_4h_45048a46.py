import pandas as pd
import numpy as np

# Barras de 4 horas => 24 / 4 = 6 barras por día calendario completo.
# Es una constante estructural del timeframe (no depende de los datos),
# no un parámetro libre ni un cálculo sobre información futura.
BARS_PER_DAY = 6

PARAM_SPACE = {
    "d": (0, 4, "int"),       # día objetivo: 0=lunes ... 4=viernes
    "M": (3, 30, "int"),      # nº de barras cerradas para el momentum previo
    "s": (0.5, 5.0, "float"), # multiplicador de ATR para el stop
    "N": (5, 30, "int"),      # periodo del ATR
}


def indicators(df, d, M, s, N):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    idx = df.index

    # Día de la semana de CADA barra: se conoce en cuanto la barra abre,
    # no requiere información futura.
    day_of_week = pd.Series(idx.dayofweek, index=idx)

    # Posición de la barra dentro de su día (0, 1, 2, ...), contada solo
    # con barras ya vistas (causal: cumcount respeta el orden temporal
    # del índice, nunca mira hacia adelante).
    day_key = pd.Series(idx.date, index=idx)
    bar_in_day = day_key.groupby(day_key).cumcount()

    is_first_bar_of_day = bar_in_day == 0
    # "Última barra del día" se define con el nº fijo de barras/día del
    # timeframe (constante conocida de antemano), NO mirando si la
    # siguiente barra pertenece a otro día (eso sí sería futuro).
    is_last_bar_of_day = bar_in_day == (BARS_PER_DAY - 1)

    # Rendimiento acumulado de las últimas M barras, evaluado con
    # shift(1): usa exclusivamente cierres de barras ya cerradas antes
    # de la apertura de la barra actual.
    momentum = close.pct_change(M).shift(1)

    # ATR estándar (rango verdadero medio de N barras), calculado con
    # datos de cada barra hasta su propio cierre. Cuando se usa para
    # fijar el stop de una entrada que abre en el open de la barra
    # actual, generate_signals lo desplaza un periodo adicional para no
    # incorporar el high/low de la barra todavía en curso.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(N).mean()

    out = pd.DataFrame(
        {
            "day_of_week": day_of_week,
            "bar_in_day": bar_in_day,
            "is_first_bar_of_day": is_first_bar_of_day.astype(float),
            "is_last_bar_of_day": is_last_bar_of_day.astype(float),
            "momentum": momentum,
            "atr": atr,
        },
        index=idx,
    )
    return out


def generate_signals(df, d, M, s, N):
    ind = indicators(df, d, M, s, N)

    day_of_week = ind["day_of_week"]
    is_first_bar_of_day = ind["is_first_bar_of_day"] > 0.5
    is_last_bar_of_day = ind["is_last_bar_of_day"] > 0.5
    momentum = ind["momentum"]

    # ATR conocido ANTES de la apertura de la barra actual: se usa el
    # valor calculado hasta la barra anterior, evitando el high/low de
    # la propia barra de entrada (que aún no se ha formado al abrir).
    atr_at_open = ind["atr"].shift(1)

    # Día de la semana de la barra ANTERIOR: sirve de salvaguarda
    # causal (usa solo el pasado) para cerrar la posición si el día
    # objetivo terminase con menos de BARS_PER_DAY barras (festivos,
    # huecos de fin de semana, etc.) y nunca se alcanzara
    # is_last_bar_of_day.
    prev_day_of_week = day_of_week.shift(1)

    entry_condition = (
        is_first_bar_of_day & (day_of_week == d) & (momentum > 0)
    ).fillna(False)

    exit_by_day_close = (is_last_bar_of_day & (day_of_week == d)).fillna(False)
    exit_by_day_rollover = (
        is_first_bar_of_day & (prev_day_of_week == d)
    ).fillna(False)
    day_exit_condition = exit_by_day_close | exit_by_day_rollover

    open_ = df["open"].to_numpy()
    low_ = df["low"].to_numpy()
    entry_cond_arr = entry_condition.to_numpy()
    day_exit_arr = day_exit_condition.to_numpy()
    atr_arr = atr_at_open.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_price = -np.inf

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                in_position = True
                entry_price = open_[i]
                atr_val = atr_arr[i]
                if not np.isfinite(atr_val):
                    atr_val = 0.0
                stop_price = entry_price - s * atr_val
                entries[i] = True
        else:
            hit_stop = low_[i] <= stop_price
            if hit_stop or day_exit_arr[i]:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits