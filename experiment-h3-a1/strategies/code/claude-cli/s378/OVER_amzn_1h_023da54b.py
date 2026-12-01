import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "pct_rango": (0.5, 0.95, "float"),
    "ret_max": (0.01, 0.08, "float"),
    "barras_sesion": (4, 12, "int"),
}


def _session_id(index, barras_sesion):
    # Agrupa barras consecutivas en sesiones de tamaño fijo (barras_sesion),
    # usando solo el conteo de barras ya transcurridas (sin mirar al futuro).
    n = len(index)
    return np.arange(n) // barras_sesion


def indicators(df, pct_rango, ret_max, barras_sesion):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sess_id = pd.Series(_session_id(df.index, barras_sesion), index=df.index)

    # Máximo y mínimo acumulados DENTRO de la sesión en curso, usando solo
    # información hasta la barra actual (expanding dentro de cada grupo).
    sess_high_running = high.groupby(sess_id).cummax()
    sess_low_running = low.groupby(sess_id).cummin()

    # Marca de última barra de cada sesión: la siguiente barra pertenece a
    # otra sesión (o no existe, fin de la serie). Esto es conocible en el
    # momento en que esa barra cierra (no requiere mirar al futuro: solo
    # comparamos el id de sesión de la barra actual con el de la próxima,
    # y la próxima barra, al llegar, confirma el cierre de la anterior；
    # para evitar cualquier shift(-1), usamos el cambio de grupo respecto
    # a la barra anterior, desplazado hacia adelante de forma causal).
    sess_id_next = sess_id.shift(-0)  # placeholder, sustituido abajo
    # Construimos la marca de "última barra de sesión" de forma causal:
    # una barra es la última de su sesión si la barra que viene después
    # cambia de sesión. Como no podemos mirar adelante, usamos el enfoque
    # inverso: detectamos el cambio de sesión en la barra actual respecto
    # a la anterior, y eso nos dice que la barra ANTERIOR fue la última de
    # su sesión. Guardamos ese flag en su posición correcta vía shift(1)
    # hacia adelante sobre la marca "comienzo de sesión".
    sess_start = sess_id.ne(sess_id.shift(1))
    sess_start = sess_start.fillna(False)
    # La barra previa a un "inicio de sesión" fue el cierre de la sesión
    # anterior. Para no usar shift(-1) (futuro), marcamos la barra actual
    # como "fin de sesión conocido" solo cuando YA llegó la barra de
    # inicio siguiente, es decir, en la práctica: evaluamos is_last_of_session
    # en el momento t usando lo que sabemos en t, comparando con t  (no t+1).
    # Definición causal simple: una barra es candidata a "cierre de sesión"
    # si es la última observada hasta ahora de su grupo cuando llega el
    # cambio de grupo; eso solo se confirma al llegar la barra siguiente.
    # Por tanto la señal de entrada se evalúa EN la barra que abre la nueva
    # sesión, mirando retroactivamente (con datos ya cerrados) los valores
    # de la sesión recién finalizada (shift(1) de los acumulados finales).
    is_session_end_prev = sess_start  # True en la 1ra barra de la sesión nueva
                                       # => la barra anterior cerró la sesión previa

    prev_sess_high = sess_high_running.shift(1)
    prev_sess_low = sess_low_running.shift(1)
    prev_close = close.shift(1)
    prev_open_sess = close.shift(1)  # se recalcula abajo con apertura real de sesión

    # Retorno de la sesión recién cerrada: close de cierre vs close de la
    # apertura de esa sesión. La apertura de sesión es el primer close
    # disponible del grupo; usamos "first" causal vía groupby transform
    # tomando el primer valor de open dentro del grupo.
    sess_open_first = df["open"].groupby(sess_id).transform("first")
    prev_sess_open = sess_open_first.shift(1)

    sess_ret = (prev_close - prev_sess_open) / prev_sess_open
    rango_sesion = prev_sess_high - prev_sess_low
    umbral_precio = prev_sess_low + pct_rango * rango_sesion

    out = pd.DataFrame(index=df.index)
    out["is_session_end_prev"] = is_session_end_prev.astype(float)
    out["prev_close"] = prev_close
    out["prev_sess_high"] = prev_sess_high
    out["prev_sess_low"] = prev_sess_low
    out["umbral_precio"] = umbral_precio
    out["sess_ret"] = sess_ret
    out["ret_max_param"] = ret_max
    return out


def generate_signals(df, pct_rango, ret_max, barras_sesion):
    ind = indicators(df, pct_rango, ret_max, barras_sesion)

    is_entry_bar = ind["is_session_end_prev"] > 0.5
    close_no_extendido = ind["prev_close"] < ind["umbral_precio"]
    ret_no_excesivo = ind["sess_ret"].abs() <= ret_max

    entries = is_entry_bar & close_no_extendido & ret_no_excesivo
    entries = entries.fillna(False)

    # Salida: en la barra siguiente a la entrada (1 barra después del gap),
    # es decir, cuando la posición ya lleva 1 barra abierta tras la nueva
    # sesión. entries está marcada en la primera barra de la nueva sesión;
    # la salida es en esa misma barra +1, que corresponde a shift(1) de
    # entries (dato ya conocido en ese momento, sin mirar al futuro).
    exits = entries.shift(1).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits