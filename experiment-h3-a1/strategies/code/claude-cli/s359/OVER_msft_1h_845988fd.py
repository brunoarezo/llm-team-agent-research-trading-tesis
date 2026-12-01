import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_cap": (0.0, 0.05, "float"),
    "range_mult": (0.5, 2.5, "float"),
    "avg_window": (10, 40, "int"),
    "hold_sessions": (1, 5, "int"),
}


def _session_date(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, ret_cap, range_mult, avg_window, hold_sessions):
    date = _session_date(df)
    grp = df.groupby(date)

    # Apertura de la sesión: conocida desde la primera barra del día,
    # nunca depende de barras futuras dentro del mismo día.
    session_open = grp["open"].transform("first")

    # High/low ACUMULADOS dentro de la sesión (solo usan barras ya vistas
    # de ese mismo día, nunca el high/low final del día completo).
    session_high_cum = grp["high"].cummax()
    session_low_cum = grp["low"].cummin()
    session_range = session_high_cum - session_low_cum

    # Retorno de la sesión hasta la barra actual (close actual vs open
    # conocido del día), sin usar el close final del día en barras previas.
    session_ret = (df["close"] - session_open) / session_open

    # Rango diario FINAL por fecha, calculado a nivel de día (no de barra),
    # y usado SOLO desplazado una sesión hacia atrás (shift positivo => solo
    # pasado) para construir el promedio de rangos de sesiones ya cerradas.
    daily = df.groupby(date).agg(day_high=("high", "max"), day_low=("low", "min"))
    daily["day_range"] = daily["day_high"] - daily["day_low"]
    daily["avg_range"] = daily["day_range"].shift(1).rolling(avg_window).mean()

    avg_range = date.map(daily["avg_range"])
    range_ratio = session_range / avg_range

    out = pd.DataFrame(
        {
            "session_open": session_open,
            "session_ret": session_ret,
            "session_range": session_range,
            "avg_range": avg_range,
            "range_ratio": range_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ret_cap, range_mult, avg_window, hold_sessions):
    date = _session_date(df)
    grp = df.groupby(date)

    # Posición estructural (de calendario, no de precio) dentro de cada
    # sesión: primera y última barra disponibles de esa fecha.
    bar_count = grp["close"].transform("size")
    bar_pos = grp.cumcount()
    is_first_bar = bar_pos == 0
    is_last_bar = bar_pos == (bar_count - 1)

    ind = indicators(df, ret_cap, range_mult, avg_window, hold_sessions)
    session_ret = ind["session_ret"]
    range_ratio = ind["range_ratio"]

    valid = range_ratio.notna() & session_ret.notna()

    raw_entry = (
        is_last_bar
        & valid
        & (session_ret < ret_cap)
        & (range_ratio < range_mult)
    )

    # Índice entero de sesión (orden temporal de los días hábiles presentes).
    unique_dates = pd.Index(sorted(date.unique()))
    date_to_idx = {d: i for i, d in enumerate(unique_dates)}
    day_idx = date.map(date_to_idx)

    # Señal de entrada "por día" (una sola marca por sesión, en su última
    # barra). Se construye solo con información ya generada (pasado).
    entry_by_day = pd.Series(raw_entry.to_numpy(), index=day_idx.to_numpy())
    entry_by_day = entry_by_day.groupby(level=0).max()

    # La salida de la sesión actual depende ÚNICAMENTE de si una sesión
    # anterior (día_actual - hold_sessions) generó entrada en su última
    # barra: referencia estrictamente al pasado, nunca al futuro.
    target_day = day_idx - hold_sessions
    exit_flag = target_day.map(entry_by_day).fillna(False).astype(bool)

    exits = (is_first_bar & exit_flag).fillna(False)
    entries = raw_entry.fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits