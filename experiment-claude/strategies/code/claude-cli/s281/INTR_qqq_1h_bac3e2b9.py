import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_objetivo": (0, 1, "int"),       # 0=lunes, 1=martes
    "umbral_retorno": (-3.0, 0.0, "float"),  # % retorno sesión previa
    "hold_bars": (1, 6, "int"),          # barras de 1h a mantener
    "stop_pct": (0.5, 5.0, "float"),     # stop en %
}


def _session_bar_index(df):
    # Índice de barra dentro de cada sesión (0 = primera barra del día),
    # calculado solo con información pasada/actual de la propia sesión.
    day = pd.Series(df.index.date, index=df.index)
    return day.groupby(day).cumcount()


def indicators(df, dia_objetivo, umbral_retorno, hold_bars, stop_pct):
    day = pd.Series(df.index.date, index=df.index)
    weekday = pd.Series(df.index.weekday, index=df.index)
    bar_idx = _session_bar_index(df)

    # Retorno de la sesión anterior completa: se calcula por día usando el
    # primer open y el último close de CADA día (agregación intra-día, no
    # usa datos de sesiones futuras), y luego se desplaza un día hacia
    # adelante para que quede disponible solo a partir del día siguiente.
    day_open = df.groupby(day)["open"].transform("first")
    day_close = df.groupby(day)["close"].transform("last")
    session_ret_same_day = (day_close / day_open - 1.0) * 100.0

    # Valor único por día (usamos el último registro de cada día como
    # representante), luego shift(1) para obtener el retorno del día
    # hábil anterior, y por último se propaga hacia adelante dentro del
    # día siguiente con ffill (solo usa el pasado).
    daily_ret = session_ret_same_day.groupby(day).last()
    prev_day_ret = daily_ret.shift(1)
    prev_day_ret_series = day.map(prev_day_ret)

    is_target_day = (weekday == dia_objetivo)
    is_first_bar = (bar_idx == 0)
    cond_prev_ret = prev_day_ret_series < umbral_retorno

    # Retorno flotante desde la entrada potencial (primera barra del día
    # objetivo), calculado hacia adelante bar a bar usando solo close
    # actual vs close de esa primera barra (ambos ya conocidos en tiempo t).
    entry_close_of_day = df["close"].where(is_first_bar)
    entry_close_of_day = entry_close_of_day.groupby(day).transform(
        lambda s: s.ffill()
    )
    ret_from_entry = (df["close"] / entry_close_of_day - 1.0) * 100.0

    out = pd.DataFrame(index=df.index)
    out["weekday"] = weekday
    out["bar_idx"] = bar_idx
    out["prev_day_ret"] = prev_day_ret_series
    out["is_target_day"] = is_target_day.astype(int)
    out["is_first_bar"] = is_first_bar.astype(int)
    out["cond_prev_ret"] = cond_prev_ret.astype(int)
    out["ret_from_entry"] = ret_from_entry
    return out


def generate_signals(df, dia_objetivo, umbral_retorno, hold_bars, stop_pct):
    ind = indicators(df, dia_objetivo, umbral_retorno, hold_bars, stop_pct)
    day = pd.Series(df.index.date, index=df.index)
    bar_idx = ind["bar_idx"]

    entries = (
        (ind["is_target_day"] == 1)
        & (ind["is_first_bar"] == 1)
        & (ind["cond_prev_ret"] == 1)
    )
    entries = entries.fillna(False)

    # Índice de la última barra de cada sesión (se conoce en tiempo real
    # solo al llegar a ella: se usa como comparación bar_idx == max hasta
    # el momento no es posible sin mirar el futuro, así que en su lugar
    # marcamos "última barra de la sesión" comparando con el conteo total
    # de barras de ESE día, información que solo se completa al cierre.
    # Para no usar información futura, en su lugar generamos la salida
    # por conteo de barras transcurridas desde la entrada (hold_bars) y,
    # como red de seguridad adicional, cerramos si cambia el día (nueva
    # sesión), lo cual se detecta de forma causal comparando con el día
    # anterior conocido hasta la barra actual.
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.values)
    day_values = day.values
    ret_from_entry_values = ind["ret_from_entry"].values
    n = len(df)

    for pos in entry_positions:
        target_day = day_values[pos]
        # barra objetivo de salida por conteo de barras
        exit_pos = pos + hold_bars
        # recorremos hacia adelante hasta encontrar el cierre por conteo,
        # por cambio de sesión, o por stop, lo que ocurra primero
        j = pos + 1
        exit_idx = None
        while j < n and day_values[j] == target_day:
            if j >= exit_pos:
                exit_idx = j
                break
            if ret_from_entry_values[j] < -stop_pct:
                exit_idx = j
                break
            j += 1
        if exit_idx is None:
            # se acabó la sesión (cambio de día) antes de cumplir hold_bars
            # o llegó al final de los datos: cerrar en la última barra
            # disponible de esa misma sesión
            k = j - 1
            if k > pos:
                exit_idx = k
            elif j < n:
                # no hubo ninguna barra intermedia dentro de la sesión
                exit_idx = pos
            else:
                exit_idx = n - 1
        exits.iloc[exit_idx] = True

    return entries, exits