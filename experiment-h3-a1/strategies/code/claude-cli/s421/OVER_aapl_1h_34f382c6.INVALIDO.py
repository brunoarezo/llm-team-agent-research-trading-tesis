import pandas as pd
import numpy as np

PARAM_SPACE = {
    "weak_close_thr": (0.0, 0.03, "float"),
    "close_pos_thr": (0.1, 0.6, "float"),
}


def _day_key(df):
    # Clave de día hábil (fecha calendario) para agrupar las barras de 1h
    # de cada sesión regular.
    idx = df.index
    if hasattr(idx, "normalize"):
        return pd.Series(idx.normalize(), index=idx)
    return pd.Series(pd.to_datetime(idx).normalize(), index=idx)


def indicators(df, weak_close_thr, close_pos_thr):
    day_key = _day_key(df)
    grp_close = df["close"].groupby(day_key)
    grp_high = df["high"].groupby(day_key)
    grp_low = df["low"].groupby(day_key)

    # Apertura del día: conocida desde la primera barra, válida para todas
    # las barras posteriores del mismo día (sin mirar al futuro).
    day_open = df["open"].groupby(day_key).transform("first")

    # Máximo/mínimo ACUMULADOS dentro del día hasta la barra actual: en la
    # última barra de la sesión coinciden con el máximo/mínimo de todo el
    # día, pero en barras intermedias solo usan lo ya observado.
    running_high = grp_high.cummax()
    running_low = grp_low.cummin()

    ret_sesion = df["close"] / day_open - 1.0
    rng = (running_high - running_low)
    close_pos = (df["close"] - running_low) / rng.replace(0.0, np.nan)

    is_first_bar = ~day_key.duplicated(keep="first")
    is_last_bar = ~day_key.duplicated(keep="last")

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["ret_sesion"] = ret_sesion
    out["close_pos"] = close_pos
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["weak_close_ok"] = (ret_sesion <= -weak_close_thr).astype(float)
    out["close_pos_ok"] = (close_pos <= close_pos_thr).astype(float)
    return out


def generate_signals(df, weak_close_thr, close_pos_thr):
    ind = indicators(df, weak_close_thr, close_pos_thr)
    day_key = _day_key(df)

    is_last_bar = ind["is_last_bar"] > 0.5
    is_first_bar = ind["is_first_bar"] > 0.5

    weak_close = ind["ret_sesion"] <= -weak_close_thr
    low_close_pos = ind["close_pos"] <= close_pos_thr

    entries = is_last_bar & weak_close & low_close_pos
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    # Orden de días tal como aparecen en los datos (ya vienen ordenados
    # cronológicamente). Para cada barra de entrada (última barra de un
    # día), la salida es la primera barra del día hábil siguiente.
    unique_days = pd.unique(day_key.values)
    first_bar_time_by_day = {}
    first_bar_series = df.index[is_first_bar.values]
    first_bar_days = day_key.values[is_first_bar.values]
    for d, t in zip(first_bar_days, first_bar_series):
        first_bar_time_by_day[d] = t

    day_to_pos = {d: i for i, d in enumerate(unique_days)}
    last_idx = df.index[-1]

    entry_positions = np.where(entries.values)[0]
    for pos in entry_positions:
        ts = df.index[pos]
        d = day_key.loc[ts]
        order = day_to_pos[d]
        if order + 1 < len(unique_days):
            next_day = unique_days[order + 1]
            exit_ts = first_bar_time_by_day.get(next_day, last_idx)
        else:
            # No existe día hábil siguiente en los datos: usar la última
            # barra disponible como salida de emergencia.
            exit_ts = last_idx
        exits.loc[exit_ts] = True

    return entries, exits