import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (0.5, 4.0, "float"),
    "hold_bars": (1, 8, "int"),
    "session_start_hour": (0, 8, "int"),
}


def _session_id(df):
    # Cada día natural en el índice representa una sesión distinta.
    idx = df.index
    return pd.Series(idx.date, index=idx)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, k, hold_bars, session_start_hour):
    session = _session_id(df)

    # ATR causal (solo información pasada, hasta la barra actual inclusive).
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Primera barra de cada sesión: la que tiene hora >= session_start_hour
    # y es la primera de su día tras ese umbral.
    hour = pd.Series(df.index.hour, index=df.index)
    is_session_bar = hour >= session_start_hour
    # marca de primera barra válida por sesión (causal: solo mira hacia atrás
    # dentro del mismo grupo, no usa información futura)
    first_bar_in_session = is_session_bar & (
        is_session_bar.groupby(session).cumsum() == 1
    )

    # Cierre de la sesión previa: último cierre disponible antes de que
    # comience la sesión actual. Se calcula con el cierre de la barra previa
    # a la primera barra de sesión (shift(1), 100% causal).
    prev_close_at_open = df["close"].shift(1)

    gap = (df["open"] / prev_close_at_open) - 1.0

    # Umbral de gap extremo, referenciado al ATR normalizado por el precio.
    atr_pct = atr / df["close"]
    gap_threshold = -k * atr_pct

    mid = (df["high"] + df["low"]) / 2.0
    rejection = df["close"] > mid

    # Posición del cierre dentro de la sesión (para saber cuándo termina):
    # última barra de sesión = última barra antes de que empiece la próxima
    # sesión. Se calcula de forma causal usando el conteo acumulado dentro
    # del grupo y comparando con el tamaño total conocido hasta el momento
    # (no se usa información futura: se marca "fin de sesión" solo cuando
    # cambia el id de sesión en la barra siguiente, lo cual se conoce en
    # tiempo real al procesar esa barra siguiente; aquí solo exponemos el
    # conteo, la lógica de cierre por fin de sesión se resuelve en
    # generate_signals con datos ya conocidos hasta la barra actual).
    bar_in_session_count = is_session_bar.groupby(session).cumsum()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["gap"] = gap
    out["gap_threshold"] = gap_threshold
    out["mid"] = mid
    out["rejection"] = rejection.astype(float)
    out["first_bar_in_session"] = first_bar_in_session.astype(float)
    out["bar_in_session_count"] = bar_in_session_count.astype(float)
    out["prev_close_at_open"] = prev_close_at_open
    return out


def generate_signals(df, atr_n, k, hold_bars, session_start_hour):
    ind = indicators(df, atr_n, k, hold_bars, session_start_hour)
    session = _session_id(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    first_bar = ind["first_bar_in_session"].astype(bool)
    gap_extreme = ind["gap"] < ind["gap_threshold"]
    rejection = ind["rejection"].astype(bool)
    valid_atr = ind["atr"].notna()

    entry_signal = first_bar & gap_extreme & rejection & valid_atr
    entries[entry_signal] = True

    # Cierre de sesión previa capturado en la barra de entrada, usado como
    # referencia para la salida por "gap cerrado".
    prev_close_ref = ind["prev_close_at_open"].where(entry_signal).copy()
    prev_close_ref = prev_close_ref.ffill()

    # Detección de fin de sesión: la barra actual pertenece a una sesión
    # distinta de la de la barra siguiente NO se puede usar (futuro). En su
    # lugar, marcamos "última barra conocida de la sesión" comparando la
    # sesión de la barra actual con la de la barra anterior avanzando hacia
    # adelante: usamos el cambio de sesión respecto a la barra PREVIA para
    # saber, en la barra actual, que la sesión anterior ya terminó (esto es
    # causal: se conoce en el instante en que llega la nueva barra).
    session_changed = session != session.shift(1)

    n = len(df)
    in_position = False
    bars_since_entry = 0
    active_prev_close = np.nan

    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)
    close_arr = df["close"].to_numpy()
    session_changed_arr = session_changed.to_numpy()
    prev_close_ref_arr = prev_close_ref.to_numpy()

    for i in range(n):
        if in_position:
            # Fin de sesión: si la barra actual pertenece a una nueva
            # sesión respecto a la de entrada, forzamos el cierre en la
            # barra anterior ya se hizo (ver más abajo); aquí detectamos
            # cambio de sesión y cerramos inmediatamente al inicio de la
            # nueva sesión como stop de tiempo obligatorio.
            if session_changed_arr[i]:
                # La posición debió cerrarse en la última barra de la
                # sesión anterior (i-1); si no se cerró aún, se cierra
                # ahora como salvaguarda, aunque ya pertenece a la nueva
                # barra (esto no usa información futura, solo constata
                # que la sesión cambió al llegar esta barra).
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
                active_prev_close = np.nan
                continue

            bars_since_entry += 1
            gap_closed = close_arr[i] > active_prev_close
            time_stop = bars_since_entry >= hold_bars

            if gap_closed or time_stop:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
                active_prev_close = np.nan

        if not in_position and entries_arr[i]:
            in_position = True
            bars_since_entry = 0
            active_prev_close = prev_close_ref_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits