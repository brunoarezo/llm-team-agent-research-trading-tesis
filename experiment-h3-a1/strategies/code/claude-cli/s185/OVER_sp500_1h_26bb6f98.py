import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Prima overnight del S&P 500 condicionada a apertura débil y recuperación
# de sesión.
#
# Lógica (toda causal, sin usar información de barras futuras):
#   - Se detecta la barra de APERTURA de sesión como la barra cuya hora
#     coincide con `session_open_hour` (atributo propio de la barra, no
#     requiere mirar adelante).
#   - Se detecta la barra de CIERRE de sesión como la barra cuya hora
#     coincide con `session_close_hour`.
#   - Dentro de cada sesión (agrupando por el contador acumulado de
#     aperturas) se calcula, con funciones estrictamente causales
#     (cummax/cummin/transform('first')), el retorno de sesión hasta la
#     barra actual y la posición del cierre dentro del rango de sesión
#     hasta la barra actual.
#   - En la barra de cierre de sesión se entra largo si el retorno de
#     sesión es débil/negativo, el cierre se sitúa en la parte alta del
#     rango de sesión (recuperación) y el rango de sesión no es
#     anormalmente amplio respecto al ATR de sesiones previas (calculado
#     únicamente con sesiones YA cerradas, excluyendo la sesión en curso).
#   - Se sale en la primera barra de la siguiente sesión (barra de
#     apertura). Como red de seguridad interna (no parametrizable, pues
#     solo afecta al "cuándo cerrar por tiempo" y no debe multiplicar los
#     parámetros libres) se fuerza el cierre si no aparece ninguna barra
#     de apertura en las HOLD_BARS_MAX barras siguientes a la entrada.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "session_open_hour": (0, 23, "int"),
    "session_close_hour": (0, 23, "int"),
    "ret_umbral": (-2.0, 2.0, "float"),
    "recovery_frac": (0.5, 0.95, "float"),
    "rango_max_atr": (1.0, 4.0, "float"),
}

# Constante interna (no es parámetro libre porque no debe escalar ni
# reponderar la señal, solo actúa como salvaguarda de tiempo máximo en
# barras si nunca se detecta la reapertura).
_HOLD_BARS_MAX = 40
# Constante interna: número de sesiones ya cerradas usadas para el ATR de
# rango de sesión (fija, no forma parte de PARAM_SPACE).
_ATR_N_SESSIONS = 10


def indicators(df, session_open_hour, session_close_hour, ret_umbral, recovery_frac, rango_max_atr):
    hours = df.index.hour

    is_first_bar = pd.Series(hours == session_open_hour, index=df.index)
    is_last_bar = pd.Series(hours == session_close_hour, index=df.index)

    # Identificador de sesión: se incrementa en cada barra de apertura.
    sess_id = is_first_bar.cumsum()
    grp = df.groupby(sess_id)

    # Apertura de la sesión en curso (siempre una barra anterior o igual a
    # la actual dentro del mismo grupo -> causal).
    session_open = grp["open"].transform("first")

    # Máximo/mínimo acumulados DENTRO de la sesión hasta la barra actual
    # (cummax/cummin son estrictamente causales).
    session_high_so_far = grp["high"].cummax()
    session_low_so_far = grp["low"].cummin()
    session_range_so_far = session_high_so_far - session_low_so_far

    session_ret = (df["close"] - session_open) / session_open * 100.0

    range_safe = session_range_so_far.replace(0.0, np.nan)
    close_pos_in_range = (df["close"] - session_low_so_far) / range_safe

    # Rango completo de cada sesión, disponible únicamente en su barra de
    # cierre (donde cummax/cummin ya han visto toda la sesión transcurrida).
    full_range_at_close = session_range_so_far.where(is_last_bar)
    compact = full_range_at_close.dropna()

    # Media móvil del rango de las `_ATR_N_SESSIONS` sesiones previas,
    # desplazada una sesión para excluir la sesión en curso (evita usar el
    # propio rango de la sesión actual en su umbral).
    atr_compact = compact.rolling(_ATR_N_SESSIONS, min_periods=1).mean().shift(1)
    atr_sessions = atr_compact.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["session_ret"] = session_ret
    out["close_pos_in_range"] = close_pos_in_range
    out["session_range_so_far"] = session_range_so_far
    out["atr_sessions"] = atr_sessions
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    return out


def generate_signals(df, session_open_hour, session_close_hour, ret_umbral, recovery_frac, rango_max_atr):
    ind = indicators(df, session_open_hour, session_close_hour, ret_umbral, recovery_frac, rango_max_atr)

    cond_ret_debil = ind["session_ret"] <= ret_umbral
    cond_recuperacion = ind["close_pos_in_range"] >= recovery_frac
    cond_rango_ok = ind["session_range_so_far"] <= (rango_max_atr * ind["atr_sessions"])

    entries = (
        ind["is_last_bar"].astype(bool)
        & cond_ret_debil.fillna(False)
        & cond_recuperacion.fillna(False)
        & cond_rango_ok.fillna(False)
    )

    exits_session = ind["is_first_bar"].astype(bool)

    # Añadimos la salida incondicional por tiempo máximo en barras si no
    # aparece ninguna barra de apertura de sesión dentro de la ventana de
    # seguridad.
    exit_arr = exits_session.to_numpy().copy()
    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exits_session_arr = exits_session.to_numpy()

    for pos in entry_positions:
        limit = min(pos + _HOLD_BARS_MAX, n - 1)
        if limit <= pos:
            continue
        window = exits_session_arr[pos + 1: limit + 1]
        if not window.any():
            exit_arr[limit] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries.fillna(False), exits.fillna(False)