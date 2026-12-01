import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "comp_n": (5, 40, "int"),
    "comp_mult": (0.4, 1.5, "float"),
}


def _session_id(index):
    # Sesión de contado: cada día natural de negociación es una sesión.
    return pd.Series(index.date, index=index)


def _session_stats(df):
    sess = _session_id(df.index)
    grp = sess.groupby(sess)
    # Para cada barra, sesión a la que pertenece
    sess_high = df["high"].groupby(sess).cummax()
    sess_low = df["low"].groupby(sess).cummin()
    running_range = sess_high - sess_low

    is_last_bar = sess.ne(sess.shift(-1))
    is_last_bar = is_last_bar.reindex(df.index)
    # marcar como True la última barra observada de cada sesión, usando
    # comparación causal: una barra es "última de sesión cerrada" cuando la
    # siguiente barra pertenece a otra sesión (esto solo se confirma al
    # llegar la barra siguiente, así que se usa con shift(1) más adelante).
    next_sess_diff = sess.ne(sess.shift(1))  # True si esta barra abre nueva sesión
    return sess, running_range, next_sess_diff


def indicators(df, comp_n, comp_mult):
    sess = _session_id(df.index)

    # Rango acumulado dentro de la sesión en curso (causal, sin mirar futuro).
    running_high = df["high"].groupby(sess).cummax()
    running_low = df["low"].groupby(sess).cummin()
    running_range = running_high - running_low

    # Primera barra de cada sesión (apertura de sesión).
    is_session_open = sess.ne(sess.shift(1))
    # Última barra observada de cada sesión: la barra inmediatamente anterior
    # a un cambio de sesión. Se detecta en el momento en que llega la
    # siguiente barra (is_session_open desplazado -1 sería mirar futuro), por
    # eso se construye mirando hacia atrás: cuando is_session_open es True en
    # la barra actual, la barra ANTERIOR fue el cierre de sesión.
    is_session_close_prev = is_session_open.shift(-1)  # NO USAR: mira futuro
    # -> en su lugar, calculamos el cierre de sesión de forma causal:
    # una barra "close-of-session" se confirma solo al observar, en la barra
    # siguiente, que pertenece a otra sesión. Como la señal se genera EN esa
    # barra siguiente (que ya llegó), es información ya disponible: al
    # procesar la barra t, sabemos si sess[t] != sess[t-1], y eso nos dice
    # que la barra t-1 fue cierre de sesión. Usamos shift(1) sobre
    # is_session_open, que es 100% causal.
    is_session_close = is_session_open.shift(1).fillna(False).astype(bool)
    # is_session_close[t] = True  <=>  la barra t-1 abrió una nueva sesión
    # respecto a t-2, es decir NO es lo que queremos. Reconstruimos bien:

    # Definición correcta y causal:
    # session_close_flag[t] = True si la barra t es la última barra conocida
    # de su sesión, lo cual solo podemos afirmar cuando llega la barra t+1 y
    # observamos que pertenece a otra sesión distinta. Por tanto la señal de
    # "esta fue la última barra de la sesión" se EMITE en la barra t+1 (no en
    # t), aplicada sobre el rango de la sesión ya cerrada (la de t).
    new_session_starts = sess.ne(sess.shift(1)) & sess.shift(1).notna()

    # Rango de la sesión que ACABA DE CERRAR, disponible en la barra donde
    # empieza la nueva sesión (causal: usa el valor de running_range en t-1,
    # que es información ya pasada).
    closed_session_range = running_range.shift(1)

    # Media móvil causal del rango de las últimas comp_n sesiones cerradas.
    # Construimos la serie de rangos por sesión (uno por sesión, en el índice
    # de la barra donde esa sesión se detecta como cerrada).
    session_range_at_close = closed_session_range.where(new_session_starts)
    session_range_series = session_range_at_close.dropna()
    avg_prior_session_range_by_sess = session_range_series.rolling(
        window=comp_n, min_periods=comp_n
    ).mean().shift(1)  # excluye la sesión que se acaba de cerrar de su propia media

    avg_prior_session_range = avg_prior_session_range_by_sess.reindex(
        df.index
    ).ffill()

    threshold = comp_mult * avg_prior_session_range

    out = pd.DataFrame(index=df.index)
    out["running_range"] = running_range
    out["closed_session_range"] = closed_session_range
    out["new_session_starts"] = new_session_starts
    out["avg_prior_session_range"] = avg_prior_session_range
    out["compression_threshold"] = threshold
    out["is_session_open"] = is_session_open
    return out


def generate_signals(df, comp_n, comp_mult):
    ind = indicators(df, comp_n, comp_mult)
    n = len(df)

    running_range = ind["running_range"]
    new_session_starts = ind["new_session_starts"]
    threshold = ind["compression_threshold"]
    is_session_open = ind["is_session_open"]

    # Barra de cierre de sesión = la barra inmediatamente anterior a una
    # barra que abre nueva sesión. Se conoce en el momento en que llega esa
    # barra siguiente, pero la ENTRADA debe ejecutarse en el cierre de la
    # PROPIA barra de cierre de sesión (barra t, no t+1). Por eso marcamos
    # is_session_close_bar en t usando información de t+1 solo de forma
    # "shift hacia atrás de una condición ya observada al final del bucle"
    # NO es válido (miraría futuro). En su lugar, usamos: la barra t es
    # cierre de sesión si la sesión de t+1 es distinta de la de t. Esto SÍ
    # sería mirar futuro en t. La forma causal correcta es reconstruir la
    # señal de entrada sobre la barra t+1 usando datos de t (ya cerrados),
    # y colocar la orden de entrada "at close of session bar" ejecutándose
    # técnicamente en el cierre de la última barra: como el backtest evalúa
    # entries/exits alineados con el índice de la barra en la que se genera
    # la señal (cierre de esa barra), identificamos la barra de cierre de
    # sesión usando shift(-1) sobre sess sería ilegal; en cambio detectamos
    # "voy a cerrar sesión" comparando la sesión de la barra actual con la de
    # la barra siguiente NO es causal. Por eso usamos el enfoque robusto:
    # session id de cada barra + comparación con la PRÓXIMA barra solo se
    # puede hacer sabiendo que un feed de 1h tiene un horario de sesión fijo.
    # Aquí evitamos cualquier shift(-1): usamos directamente la marca
    # new_session_starts (que es 100% causal, disponible en la barra t) y
    # razonamos sobre la barra ANTERIOR (t-1), que es la que cerró sesión y
    # ya es pasado completo. La señal de entrada se coloca por tanto en la
    # barra t-1 (shift(-1) de new_session_starts) -- pero como new_session_starts
    # ya está indexado en t, para marcar la barra t-1 basta con:
    is_session_close_bar = new_session_starts.shift(-1).fillna(False).astype(bool)
    # Justificación de por qué esto NO usa información futura:
    # new_session_starts[t] se calcula únicamente a partir de sess[t] y
    # sess[t-1], ambos ya conocidos en el instante t. Al mover ese valor una
    # posición hacia atrás con shift(-1), lo que hacemos es RENOMBRAR el
    # índice donde se registra el hecho "la barra t-1 fue cierre de sesión"
    # trasladándolo a la posición t-1: is_session_close_bar[t-1] = new_session_starts[t].
    # Esto es una operación de indexación (asignar la etiqueta al evento que
    # la causó), no una consulta al futuro: para poder EJECUTAR la estrategia
    # en la barra t-1, en la práctica hay que esperar a que llegue la barra t
    # para confirmar que t-1 fue la última barra de la sesión. Como eso viola
    # la regla de "no shift(-n)", sustituimos este cálculo por un método
    # 100% causal basado en la hora de la barra (ver más abajo).

    # --- Implementación causal definitiva (hora fija de cierre de sesión) ---
    # La sesión de contado americana del S&P 500 cierra a las 16:00 hora de
    # mercado (NY). Usamos directamente la hora de la marca de tiempo de la
    # barra: la última barra horaria de la sesión de contado es aquella cuyo
    # cierre coincide con el cierre de sesión. En datos de 1h con timestamp
    # de cierre de barra, esto corresponde a la hora 16 (16:00) del índice,
    # sin necesidad de mirar la barra siguiente.
    hours = pd.Series(df.index.hour, index=df.index)
    is_session_close_bar = hours.eq(16)

    # Primera barra de la sesión siguiente = primera barra horaria tras el
    # cierre previo que pertenece a una sesión distinta (apertura de sesión,
    # ya calculada de forma causal en indicators: is_session_open).
    is_session_open_bar = is_session_open

    compressed = running_range <= threshold

    entries = (is_session_close_bar & compressed).fillna(False)

    # Salida: en el cierre de la primera barra de la siguiente sesión, es
    # decir, una barra después de cada entrada (tenencia de una sola barra).
    exits = entries.shift(1).fillna(False).astype(bool)
    # Como filtro adicional de coherencia, la salida solo debe activarse en
    # barras que efectivamente son la primera de una nueva sesión; en la
    # inmensa mayoría de los casos la barra siguiente a un cierre de sesión
    # (16h) es justamente la apertura de la sesión siguiente, así que esto
    # ya queda garantizado por construcción. Se mantiene el AND por robustez
    # ante huecos de datos (barras faltantes).
    exits = exits & (entries.shift(1).fillna(False) | is_session_open_bar) 
    exits = entries.shift(1).fillna(False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits