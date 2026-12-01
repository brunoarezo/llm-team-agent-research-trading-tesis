import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_pos": (0.15, 0.55, "float"),
    "n_tendencia": (20, 120, "int"),
    "hold_bars": (4, 12, "int"),
    "session_start_hour": (8, 15, "int"),
    "session_end_hour": (16, 22, "int"),
}


def _session_id(index, session_start_hour):
    # Cada sesión empieza en la barra cuya hora >= session_start_hour y
    # termina justo antes de la siguiente barra con hora >= session_start_hour.
    # Usamos la fecha del "trading day": si la hora de la barra es anterior a
    # session_start_hour, pertenece a la sesión del día anterior (madrugada
    # residual) — pero como trabajamos en horario americano con barras 1h,
    # basta con desplazar la fecha cuando hour < session_start_hour.
    hours = index.hour
    dates = index.normalize()
    shifted_dates = dates - pd.to_timedelta((hours < session_start_hour).astype(int), unit="D")
    return shifted_dates


def indicators(df, umbral_pos, n_tendencia, hold_bars, session_start_hour, session_end_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sess_id = _session_id(df.index, session_start_hour)

    # Máximo y mínimo acumulados dentro de la sesión en curso, usando solo
    # barras ya cerradas hasta la actual inclusive (no hay fuga de futuro:
    # cummax/cummin dentro de un grupo solo mira hacia atrás).
    sess_group = pd.Series(sess_id, index=df.index)
    high_dia = high.groupby(sess_group).cummax()
    low_dia = low.groupby(sess_group).cummin()

    rango = high_dia - low_dia
    pos = (close - low_dia) / rango.replace(0.0, np.nan)

    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    # Marca si la barra actual es la última barra completa de la sesión
    # americana, es decir la barra cuya hora coincide con session_end_hour - 1
    # (la barra que CIERRA a session_end_hour). Se compara contra la sesión de
    # la barra siguiente si existe, si no, se infiere por hora.
    hours = pd.Series(df.index.hour, index=df.index)
    es_ultima_barra_sesion = (hours == (session_end_hour - 1) % 24)

    out = pd.DataFrame(index=df.index)
    out["pos_en_rango"] = pos
    out["high_dia"] = high_dia
    out["low_dia"] = low_dia
    out["sma_tendencia"] = sma_tendencia
    out["es_ultima_barra_sesion"] = es_ultima_barra_sesion.astype(float)
    return out


def generate_signals(df, umbral_pos, n_tendencia, hold_bars, session_start_hour, session_end_hour):
    ind = indicators(df, umbral_pos, n_tendencia, hold_bars, session_start_hour, session_end_hour)

    close = df["close"]
    pos = ind["pos_en_rango"]
    sma = ind["sma_tendencia"]
    es_ultima = ind["es_ultima_barra_sesion"] > 0.5

    condicion_entrada = (
        es_ultima
        & (pos < umbral_pos)
        & (close > sma)
        & pos.notna()
        & sma.notna()
    )

    entries = condicion_entrada.fillna(False)

    # Salida incondicional: hold_bars barras después de la entrada.
    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos_idx in entry_positions:
        exit_idx = pos_idx + hold_bars
        if exit_idx < n:
            exit_arr[exit_idx] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits