import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sesiones": (10, 60, "int"),      # sesiones pasadas para estimar la volatilidad de la 1a hora
    "z_entrada": (0.5, 3.0, "float"),   # umbral de entrada en desviaciones típicas
    "h_max_barras": (4, 13, "int"),     # barras máximas en posición (salida por tiempo / cierre de sesión)
    "x_stop": (0.5, 3.0, "float"),      # stop en desviaciones típicas por debajo del precio de entrada
}


def _session_first_hour_stats(df):
    """Por cada sesión, calcula el retorno y la posición en rango de la primera
    hora (las dos primeras barras de 30min tras la apertura) y los propaga
    (ffill) hacia las barras posteriores de la MISMA sesión. No usa nada de
    sesiones ni barras futuras."""
    session_id = pd.Series(df.index.date, index=df.index)
    bar_in_session = session_id.groupby(session_id).cumcount()

    session_open = df["open"].groupby(session_id).transform("first")

    is_first_two = bar_in_session <= 1
    fh_high = df["high"].where(is_first_two).groupby(session_id).cummax()
    fh_low = df["low"].where(is_first_two).groupby(session_id).cummin()
    fh_high = fh_high.groupby(session_id).ffill()
    fh_low = fh_low.groupby(session_id).ffill()

    # el cierre de la primera hora es el close de la 2a barra (bar_in_session == 1)
    fh_close_raw = df["close"].where(bar_in_session == 1)
    fh_close = fh_close_raw.groupby(session_id).ffill()

    fh_return = fh_close / session_open - 1.0
    rango = (fh_high - fh_low).replace(0.0, np.nan)
    fh_close_pos = (fh_close - fh_low) / rango

    return session_id, bar_in_session, session_open, fh_return, fh_close_pos


def indicators(df, n_sesiones, z_entrada, h_max_barras, x_stop):
    session_id, bar_in_session, session_open, fh_return, fh_close_pos = _session_first_hour_stats(df)

    # una observación de retorno de 1a hora por sesión (disponible al cierre de la 2a barra)
    daily_return = fh_return.where(bar_in_session == 1).groupby(session_id).first()
    # desviación típica de las N sesiones ANTERIORES (excluye la sesión en curso)
    daily_std = daily_return.rolling(n_sesiones, min_periods=max(5, n_sesiones // 3)).std()
    daily_std_prev = daily_std.shift(1)

    std_prev_por_sesion = session_id.map(daily_std_prev)

    out = pd.DataFrame(index=df.index)
    out["bar_in_session"] = bar_in_session
    out["session_open"] = session_open
    out["first_hour_return"] = fh_return
    out["first_hour_close_pos"] = fh_close_pos
    out["std_first_hour_prev"] = std_prev_por_sesion
    out["entry_threshold"] = -z_entrada * std_prev_por_sesion
    out["stop_level_frac"] = x_stop * std_prev_por_sesion
    return out


def generate_signals(df, n_sesiones, z_entrada, h_max_barras, x_stop):
    ind = indicators(df, n_sesiones, z_entrada, h_max_barras, x_stop)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    session_ids = df.index.date
    bar_in_session = ind["bar_in_session"].to_numpy()
    fh_return = ind["first_hour_return"].to_numpy()
    fh_close_pos = ind["first_hour_close_pos"].to_numpy()
    entry_threshold = ind["entry_threshold"].to_numpy()
    session_open = ind["session_open"].to_numpy()
    std_prev = ind["std_first_hour_prev"].to_numpy()

    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    opens = df["open"].to_numpy()

    in_position = False
    entry_price = np.nan
    stop_level = np.nan
    bars_in_position = 0
    entered_this_session = False
    last_session = None

    for i in range(n):
        sid = session_ids[i]

        # nueva sesión: si seguía abierta una posición del día anterior, forzar
        # su cierre (sustituto causal del "cierre de sesión") y resetear estado
        if sid != last_session:
            if in_position:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                stop_level = np.nan
                bars_in_position = 0
            entered_this_session = False
            last_session = sid

        if in_position:
            bars_in_position += 1
            hit_stop = (not np.isnan(stop_level)) and (lows[i] <= stop_level)
            recovered_open = (not np.isnan(session_open[i])) and (closes[i] >= session_open[i])
            time_out = bars_in_position >= h_max_barras

            if hit_stop or recovered_open or time_out:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                stop_level = np.nan
                bars_in_position = 0
            continue

        # entrada: barra siguiente al cierre de la primera hora (bar_in_session == 2),
        # una sola vez por sesión, si el desequilibrio bajista supera el umbral y el
        # cierre de la 1a hora quedó en el tercio inferior de su rango
        if (
            bar_in_session[i] == 2
            and not entered_this_session
            and not np.isnan(entry_threshold[i])
            and not np.isnan(fh_close_pos[i])
            and fh_return[i] < entry_threshold[i]
            and fh_close_pos[i] <= (1.0 / 3.0)
        ):
            entries.iloc[i] = True
            in_position = True
            entry_price = opens[i]
            stop_level = entry_price * (1.0 - x_stop * std_prev[i])
            bars_in_position = 0
            entered_this_session = True

    return entries, exits