import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (12, 23, "int"),    # hora (0-23) de la última barra de la sesión de contado
    "open_hour": (6, 20, "int"),      # hora (0-23) de la primera barra de la sesión de contado
    "close_pos": (0.3, 0.9, "float"), # percentil mínimo del rango [low,high] exigido al cierre
    "ret_floor": (-0.02, 0.06, "float"),  # piso de retorno de sesión tolerado (retorno > -ret_floor)
    "max_bars": (5, 40, "int"),       # barras máximas en espera de la reapertura antes de forzar salida
}


def indicators(df, close_hour, open_hour, close_pos, ret_floor, max_bars):
    hours = df.index.hour

    is_close_bar = pd.Series(hours == close_hour, index=df.index)
    is_open_bar = pd.Series(hours == open_hour, index=df.index)

    # Día natural de calendario al que pertenece cada barra (para agrupar la sesión)
    day_key = pd.Series(df.index.date, index=df.index)

    # Apertura de la sesión de contado del día: se fija en la barra marcada como
    # is_open_bar y se propaga SOLO hacia adelante (ffill) dentro del mismo día.
    open_at_session_open = df["open"].where(is_open_bar)
    day_open = open_at_session_open.groupby(day_key).ffill()

    # Retorno de la sesión de contado hasta la barra actual (usa solo el open ya
    # observado de la propia sesión y el close ya cerrado de la barra actual)
    session_return = (df["close"] - day_open) / day_open

    rng = df["high"] - df["low"]
    close_range_pos = pd.Series(
        np.where(rng > 0, (df["close"] - df["low"]) / rng, 0.5),
        index=df.index,
    )

    out = pd.DataFrame(
        {
            "is_close_bar": is_close_bar.astype(float),
            "is_open_bar": is_open_bar.astype(float),
            "day_open": day_open,
            "session_return": session_return,
            "close_range_pos": close_range_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, close_hour, open_hour, close_pos, ret_floor, max_bars):
    ind = indicators(df, close_hour, open_hour, close_pos, ret_floor, max_bars)

    is_close_bar = ind["is_close_bar"].to_numpy() > 0.5
    is_open_bar = ind["is_open_bar"].to_numpy() > 0.5
    close_range_pos = ind["close_range_pos"].to_numpy()
    session_return = ind["session_return"].to_numpy()

    valid_return = ~np.isnan(session_return)
    raw_entry = (
        is_close_bar
        & (close_range_pos > close_pos)
        & valid_return
        & (session_return > -ret_floor)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            # Salida normal: primera barra de la sesión de contado siguiente.
            # Salida forzosa: si se agota max_bars sin llegar a la reapertura.
            if is_open_bar[i] or bars_since_entry >= max_bars:
                exits[i] = True
                in_position = False
                bars_since_entry = 0

        if not in_position and raw_entry[i]:
            entries[i] = True
            in_position = True
            bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s