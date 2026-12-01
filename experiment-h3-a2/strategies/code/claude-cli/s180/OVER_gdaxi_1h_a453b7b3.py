import numpy as np
import pandas as pd

# Convención de sesión europea sobre velas de 1h (se asume índice en hora
# local CET/CEST, como es habitual en datos de gdaxi). La sesión europea
# corre de 09:00 a 18:00, de modo que la barra que "cierra" la sesión es la
# que cubre 17:00-18:00 (hour == 17) y la primera barra de la sesión
# siguiente es la que cubre 09:00-10:00 (hour == 9). Estas horas son una
# convención estructural del mercado, no un parámetro de ajuste.
SESSION_START_HOUR = 9
SESSION_END_HOUR = 17
MAX_ESPERA_BARRAS = 2  # tolerancia máxima de barras sin reapertura válida

PARAM_SPACE = {
    "rango_n": (5, 30, "int"),
    "rango_mult": (0.3, 1.2, "float"),
}


def _session_close_series(df):
    """Devuelve (rango_de_sesion_en_barra_de_cierre, hour_array) sin usar
    información futura: el rango de cada sesión se acumula con cummax/cummin
    dentro del día, solo sobre las barras ya materializadas hasta la barra
    actual."""
    hour = df.index.hour
    session_mask = (hour >= SESSION_START_HOUR) & (hour <= SESSION_END_HOUR)
    date_key = pd.Series(df.index.date, index=df.index)

    session_high = df["high"].where(session_mask)
    session_low = df["low"].where(session_mask)

    running_high = session_high.groupby(date_key).cummax()
    running_low = session_low.groupby(date_key).cummin()
    session_range_running = running_high - running_low

    is_close_bar = hour == SESSION_END_HOUR
    session_range_at_close = session_range_running.where(is_close_bar)

    return session_range_running, session_range_at_close, hour


def indicators(df, rango_n, rango_mult):
    session_range_running, session_range_at_close, hour = _session_close_series(df)

    # Serie compacta solo con los valores en las barras de cierre de sesión,
    # en orden cronológico (una por día de sesión completada).
    close_values = session_range_at_close.dropna()

    # Media de los rangos de las 'rango_n' sesiones previas COMPLETAS,
    # excluyendo la sesión actual: shift(1) desplaza hacia el pasado antes
    # de promediar, así el valor en la posición i solo usa sesiones
    # i-rango_n .. i-1.
    avg_prev_close = close_values.shift(1).rolling(
        window=rango_n, min_periods=rango_n
    ).mean()

    # Se llevan ambas series al índice completo del dataframe. El forward
    # fill solo propaga hacia adelante valores ya conocidos (nunca futuros).
    session_range_at_close_full = pd.Series(np.nan, index=df.index)
    session_range_at_close_full.loc[close_values.index] = close_values.values
    session_range_at_close_full = session_range_at_close_full.ffill()

    avg_prev_range_full = pd.Series(np.nan, index=df.index)
    avg_prev_range_full.loc[avg_prev_close.index] = avg_prev_close.values
    avg_prev_range_full = avg_prev_range_full.ffill()

    threshold = rango_mult * avg_prev_range_full

    out = pd.DataFrame(
        {
            "session_range_running": session_range_running,
            "session_range_at_close": session_range_at_close_full,
            "avg_prev_session_range": avg_prev_range_full,
            "contraction_threshold": threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rango_n, rango_mult):
    ind = indicators(df, rango_n, rango_mult)
    hour = df.index.hour
    n = len(df)

    is_close_bar = hour == SESSION_END_HOUR
    is_open_bar = hour == SESSION_START_HOUR

    # Contracción: el rango de la sesión que ACABA de cerrar es menor que
    # rango_mult veces la media de las 'rango_n' sesiones previas.
    contracted = (ind["session_range_at_close"] < ind["contraction_threshold"]).to_numpy()

    entries = pd.Series(False, index=df.index)
    entries.iloc[is_close_bar & contracted] = True

    exits = pd.Series(False, index=df.index)
    entry_positions = np.where(entries.to_numpy())[0]

    for i in entry_positions:
        exited = False
        for k in range(1, MAX_ESPERA_BARRAS + 1):
            j = i + k
            if j >= n:
                break
            if is_open_bar[j]:
                exits.iloc[j] = True
                exited = True
                break
        if not exited:
            j = min(i + MAX_ESPERA_BARRAS, n - 1)
            if j > i:
                exits.iloc[j] = True

    return entries, exits