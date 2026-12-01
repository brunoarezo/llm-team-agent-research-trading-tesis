import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (10, 100, "int"),
    "stop_pct": (2.0, 15.0, "float"),
}


def indicators(df, trend_n, stop_pct):
    close = df["close"]

    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)

    is_tuesday = dow == 1
    is_thursday = dow == 3

    # última barra del martes / jueves: la siguiente barra ya no es del mismo día
    next_dow = dow.shift(-1)
    # nota: shift(-1) aquí es solo para IDENTIFICAR el cierre de día ya conocido
    # (comparamos el día actual con el día futuro únicamente a efectos de marcar
    # "es la última barra de este día"). Para no usar información futura en la
    # señal, la marca real de entrada/salida se calcula en generate_signals
    # usando únicamente el cambio de día ya observado (shift(1), pasado).
    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["sma_trend"] = sma_trend
    out["dow"] = dow
    out["is_tuesday"] = is_tuesday
    out["is_thursday"] = is_thursday
    return out


def generate_signals(df, trend_n, stop_pct):
    close = df["close"]
    dow = pd.Series(df.index.dayofweek, index=df.index)

    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    # Detectar el ÚLTIMO cierre de un día usando solo información pasada:
    # una barra es "última del día" si el día de la barra SIGUIENTE (ya ocurrida
    # en tiempo real cuando se evalúa la barra siguiente) es distinto. Como no
    # podemos mirar al futuro, en su lugar detectamos el PRIMER cierre de un
    # nuevo día (dow actual != dow anterior, usando shift(1), que es pasado) y
    # usamos la barra INMEDIATAMENTE ANTERIOR a ese cambio como "última del día
    # anterior". Esa barra anterior ya cerró y es conocida en el momento en que
    # se confirma el cambio de día en la barra actual, pero la señal debe
    # ejecutarse EN esa barra anterior, no en la actual. Para evitar mirar al
    # futuro sobre la propia serie de señales, usamos una aproximación causal
    # equivalente: una barra es "última del día" si es de martes (o jueves) y
    # la siguiente barra observada YA DEJÓ DE SER de ese día. Esto requiere
    # comparar con la barra siguiente, lo cual es información futura respecto
    # de la barra actual.
    #
    # Solución causal correcta: en datos horarios el cambio de día se conoce
    # recién en la primera barra del día nuevo. Por tanto la señal de "cierre
    # del martes" se emite, de forma causal, en la primera barra del miércoles
    # (momento en que ya es seguro que el martes cerró), tomando como precio
    # de referencia el close de la barra anterior (el verdadero último cierre
    # del martes), que ya es dato pasado disponible en ese instante.
    dow_prev = dow.shift(1)
    day_changed = dow != dow_prev

    # Primera barra del miércoles => el martes ya cerró en la barra anterior.
    tuesday_closed_confirmed = day_changed & (dow_prev == 1)
    # Primera barra del viernes => el jueves ya cerró en la barra anterior.
    thursday_closed_confirmed = day_changed & (dow_prev == 3)

    # Filtro de tendencia: usamos el close ya conocido (el de la barra anterior,
    # que es el verdadero cierre del martes) frente a su media móvil pasada.
    close_prev = close.shift(1)
    sma_prev = sma_trend.shift(1)
    trend_ok = close_prev > sma_prev

    entries = tuesday_closed_confirmed & trend_ok
    entries = entries.fillna(False)

    exits_calendar = thursday_closed_confirmed.fillna(False)

    # Stop de protección: se evalúa en cada cierre intermedio mientras la
    # posición está abierta, comparando el close actual contra el precio de
    # entrada (el close_prev capturado en la barra de entrada).
    n = len(df)
    entries_arr = entries.to_numpy()
    exits_calendar_arr = exits_calendar.to_numpy()
    close_arr = close.to_numpy()
    entry_price_arr = close_prev.to_numpy()

    exits_final = np.zeros(n, dtype=bool)
    in_position = False
    entry_price = np.nan
    stop_frac = stop_pct / 100.0

    for i in range(n):
        if in_position:
            if not np.isnan(entry_price) and close_arr[i] < entry_price * (1 - stop_frac):
                exits_final[i] = True
                in_position = False
            elif exits_calendar_arr[i]:
                exits_final[i] = True
                in_position = False

        if entries_arr[i] and not in_position:
            in_position = True
            entry_price = entry_price_arr[i]

    exits = pd.Series(exits_final, index=df.index)

    return entries, exits