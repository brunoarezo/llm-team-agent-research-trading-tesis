import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_dia": (0.3, 2.0, "float"),
    "n_atr": (5, 30, "int"),
    "tercio_umbral": (0.2, 0.45, "float"),
    "bars_per_session": (5, 9, "int"),
    "min_bar_en_sesion": (2, 6, "int"),
}


def _session_id(index, bars_per_session):
    # Agrupa barras consecutivas en sesiones de tamaño fijo (aprox. una sesión
    # regular de 1h). No usa información futura: solo cuenta barras pasadas.
    n = len(index)
    return pd.Series(np.arange(n) // bars_per_session, index=index)


def indicators(df, umbral_dia, n_atr, tercio_umbral, bars_per_session, min_bar_en_sesion):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sess_id = _session_id(df.index, bars_per_session)

    # ATR diario aproximado calculado sobre barras horarias ya cerradas
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_bars = tr.rolling(n_atr * bars_per_session, min_periods=n_atr).mean()

    # Open de la sesión en curso: primer open del grupo, propagado hacia
    # adelante dentro del mismo grupo (solo usa barras ya vistas).
    sess_open = df.groupby(sess_id)["open"].transform("first")

    # Máximo y mínimo acumulados de la sesión en curso hasta la barra actual
    # (expanding dentro de cada grupo, sin mirar al futuro).
    run_high = df.groupby(sess_id)["high"].cummax()
    run_low = df.groupby(sess_id)["low"].cummin()

    # Retorno acumulado de la sesión hasta la barra actual
    sess_return = (close - sess_open) / sess_open

    # Posición del cierre dentro del rango acumulado de la sesión (0 = mínimo, 1 = máximo)
    rng = (run_high - run_low).replace(0, np.nan)
    close_pos_in_range = (close - run_low) / rng

    # Posición de la barra dentro de la sesión (1 = primera barra, bars_per_session = última)
    bar_in_session = df.groupby(sess_id).cumcount() + 1

    out = pd.DataFrame(index=df.index)
    out["sess_id"] = sess_id
    out["atr_bars"] = atr_bars
    out["sess_return"] = sess_return
    out["close_pos_in_range"] = close_pos_in_range
    out["bar_in_session"] = bar_in_session
    out["bars_per_session"] = bars_per_session
    out["threshold_return"] = -umbral_dia * (atr_bars / close)
    return out


def generate_signals(df, umbral_dia, n_atr, tercio_umbral, bars_per_session, min_bar_en_sesion):
    ind = indicators(df, umbral_dia, n_atr, tercio_umbral, bars_per_session, min_bar_en_sesion)

    bar_in_session = ind["bar_in_session"]
    is_penultima = bar_in_session == (bars_per_session - 1)
    is_ultima = bar_in_session == bars_per_session
    sesion_avanzada = bar_in_session >= min_bar_en_sesion

    dia_debil = ind["sess_return"] < ind["threshold_return"]
    cierre_tercio_inferior = ind["close_pos_in_range"] <= tercio_umbral

    cond_entrada = (
        is_penultima
        & sesion_avanzada
        & dia_debil
        & cierre_tercio_inferior
        & ind["atr_bars"].notna()
        & ind["close_pos_in_range"].notna()
    )

    entries = cond_entrada.fillna(False)

    # Salida en la primera barra de la sesión siguiente: se marca la señal de
    # salida en la barra que es la "ultima" de la sesión actual, para que al
    # desplazar una posición abierta en esa barra, la salida natural ocurra en
    # la primera barra de la sesión siguiente. Usamos directamente la primera
    # barra de cada sesión (bar_in_session == 1), excluyendo la sesión en la
    # que se originó la propia entrada (se gestiona vía el desfase temporal
    # natural: la entrada ocurre en la penúltima barra de la sesión N, por lo
    # que la siguiente barra con bar_in_session == 1 pertenece a la sesión N+1).
    primera_barra_sesion = bar_in_session == 1

    exits = primera_barra_sesion.fillna(False)

    return entries, exits