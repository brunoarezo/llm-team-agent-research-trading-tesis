import pandas as pd

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),   # 0=lunes ... 4=viernes
    "dia_salida": (0, 4, "int"),    # 0=lunes ... 4=viernes
    "n_tend": (5, 50, "int"),       # barras de 4h para la media de tendencia
    "n_stop": (4, 40, "int"),       # barras de 4h para el stop de minimos
}


def indicators(df, dia_entrada, dia_salida, n_tend, n_stop):
    close = df["close"]
    idx = df.index

    weekday = pd.Series(idx.dayofweek, index=idx).astype(float)

    # Marca la primera barra de cada dia natural (comparacion solo contra el pasado).
    day = pd.Series(idx.normalize(), index=idx)
    is_new_day = day != day.shift(1)

    # Media movil causal sobre las barras de 4h (usa la barra actual y anteriores).
    ma = close.rolling(window=n_tend, min_periods=n_tend).mean()

    # Valor de cierre/ma de la barra inmediatamente anterior (ya cerrada, sin lookahead).
    prev_bar_close = close.shift(1)
    prev_bar_ma = ma.shift(1)

    # En la primera barra de un dia nuevo, la barra anterior es exactamente la
    # ultima barra del dia previo ya completado: se "congela" ese valor y se
    # mantiene constante durante todo el dia en curso mediante ffill causal.
    prev_day_close = prev_bar_close.where(is_new_day).ffill()
    prev_day_ma = prev_bar_ma.where(is_new_day).ffill()

    trend_diff = prev_day_close - prev_day_ma

    # Minimo de las n_stop barras previas (excluye la barra actual -> causal).
    stop_level = close.shift(1).rolling(window=n_stop, min_periods=n_stop).min()
    dist_to_stop = close - stop_level

    out = pd.DataFrame(
        {
            "weekday": weekday,
            "is_new_day": is_new_day.astype(float),
            "prev_day_close": prev_day_close,
            "prev_day_ma": prev_day_ma,
            "trend_diff": trend_diff,
            "stop_level": stop_level,
            "dist_to_stop": dist_to_stop,
        },
        index=idx,
    )
    return out


def generate_signals(df, dia_entrada, dia_salida, n_tend, n_stop):
    ind = indicators(df, dia_entrada, dia_salida, n_tend, n_stop)
    close = df["close"]

    is_new_day = ind["is_new_day"] > 0.5
    on_entry_weekday = ind["weekday"] == float(dia_entrada)
    on_exit_weekday = ind["weekday"] == float(dia_salida)
    uptrend = ind["trend_diff"] > 0.0

    # Entrada: primera barra del dia de entrada elegido, con el cierre del
    # dia anterior completo por encima de su media de tendencia.
    entries = on_entry_weekday & is_new_day & uptrend

    # Salida: primera barra del dia de salida elegido, o stop de minimos en
    # cualquier barra intradia.
    stop_hit = close < ind["stop_level"]
    exit_calendar = on_exit_weekday & is_new_day
    exits = exit_calendar | stop_hit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits