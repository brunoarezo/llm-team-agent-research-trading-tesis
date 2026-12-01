import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),   # 0=lunes ... 4=viernes (día de la semana en que se busca entrar)
    "n": (8, 60, "int"),            # ventana de barras para el filtro de "semana extendida" y el nivel de ruptura
    "h": (4, 24, "int"),            # barras que se mantiene la posición tras la entrada
}


def indicators(df, dia_entrada, n, h):
    close = df["close"]

    # Día de la semana de cada barra (0=lunes ... 6=domingo)
    weekday = pd.Series(df.index.dayofweek, index=df.index, dtype=float)

    # Máximo móvil causal de los últimos n cierres (incluye la barra actual)
    rolling_max_n = close.rolling(window=n, min_periods=n).max()

    # Marca si el cierre del viernes es (o iguala) el máximo de las últimas n barras
    is_friday = weekday == 4
    friday_at_max = ((close >= rolling_max_n) & is_friday).astype(float)

    # Se "arrastra" el último valor de viernes hacia adelante hasta el próximo viernes
    friday_flag_carried = friday_at_max.where(is_friday).ffill()

    out = pd.DataFrame(
        {
            "weekday": weekday,
            "rolling_max_n": rolling_max_n,
            "friday_at_max": friday_at_max,
            "friday_flag_carried": friday_flag_carried,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, n, h):
    ind = indicators(df, dia_entrada, n, h)
    weekday = ind["weekday"]
    rolling_max_n = ind["rolling_max_n"]
    friday_flag_carried = ind["friday_flag_carried"]

    close = df["close"]

    # Primera barra del día de la semana objetivo (p.ej. la primera barra del martes)
    is_target_day = weekday == dia_entrada
    prev_weekday = weekday.shift(1, fill_value=-1)
    first_bar_of_target_day = is_target_day & (prev_weekday != dia_entrada)

    # Filtro: el viernes previo NO debe haber cerrado en el máximo de las últimas n barras
    # (si aún no hay un viernes confirmado en el histórico, se bloquea la entrada por precaución)
    not_extended = friday_flag_carried.fillna(1.0) < 0.5

    entries = first_bar_of_target_day & not_extended & rolling_max_n.notna()
    entries = entries.astype(bool)

    # Contador de barras transcurridas desde la última entrada (0 en la barra de entrada)
    episode = entries.cumsum()
    bars_since_entry = df.groupby(episode).cumcount()
    in_open_episode = episode > 0

    # Nivel de referencia (máximo de las n barras previas, evaluado en la barra de entrada)
    ref_level = rolling_max_n.where(entries).ffill()

    exit_by_time = bars_since_entry >= h
    exit_by_breakout = close > ref_level

    exits = in_open_episode & (exit_by_time | exit_by_breakout)
    exits = exits.astype(bool)

    return entries, exits