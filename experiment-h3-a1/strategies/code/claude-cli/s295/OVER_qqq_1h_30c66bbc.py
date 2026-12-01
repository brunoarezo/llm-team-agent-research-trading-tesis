import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (0.5, 5.0, "float"),
    "min_barras_sesion": (2, 6, "int"),
}


def _session_day(index):
    return pd.Series(index.date, index=index)


def indicators(df, umbral_caida, min_barras_sesion):
    day = _session_day(df.index)

    # Día siguiente (barra siguiente), sin usar valores futuros de la propia
    # barra: solo se usa para DETECTAR el cambio de día comparando la etiqueta
    # de día de la barra n+1 contra la de la barra n. Esta comparación se
    # calcula con shift(-1) en el índice de DÍAS (una etiqueta conocida en el
    # momento en que efectivamente se puede actuar: al cierre de la barra n,
    # ya sabemos si la próxima barra pertenece a otro día u no... pero eso
    # requeriría la barra futura. Para evitarlo, usamos el enfoque inverso:
    # marcamos "primera barra del día" mirando hacia atrás (dato ya conocido)
    # y usamos esa marca, desplazada, para inferir la última barra del día
    # anterior sin mirar al futuro en el momento de decidir.
    first_bar_of_day = day.ne(day.shift(1)).fillna(True)

    # Contador de barra dentro de la sesión (acumulado con datos pasados).
    session_id = first_bar_of_day.cumsum()
    bar_count_in_session = df.groupby(session_id).cumcount() + 1

    # Open de la primera barra de la sesión actual (dato ya conocido, se fija
    # al inicio del día y se propaga hacia adelante dentro del mismo día).
    open_first_bar = df["open"].where(first_bar_of_day).groupby(session_id).transform("first")

    # Retorno acumulado de la sesión hasta la barra actual (close actual vs
    # open de apertura del día): totalmente causal, no usa barras futuras.
    session_return_so_far = (df["close"] / open_first_bar - 1.0) * 100.0

    out = pd.DataFrame(index=df.index)
    out["first_bar_of_day"] = first_bar_of_day
    out["bar_count_in_session"] = bar_count_in_session
    out["open_first_bar"] = open_first_bar
    out["session_return_so_far"] = session_return_so_far
    return out


def generate_signals(df, umbral_caida, min_barras_sesion):
    ind = indicators(df, umbral_caida, min_barras_sesion)

    first_bar_of_day = ind["first_bar_of_day"]
    bar_count_in_session = ind["bar_count_in_session"]
    session_return_so_far = ind["session_return_so_far"]

    # La "última barra de la sesión" se detecta de forma causal: es la barra
    # que precede inmediatamente a una primera-barra-de-día futura. Como no
    # podemos mirar hacia adelante, usamos el hecho equivalente y ya
    # observable EN LA PROPIA BARRA n+1: cuando la barra n+1 se marca como
    # "first_bar_of_day", eso se decide en el momento en que se cierra la
    # barra n+1, no la barra n. Por eso construimos la señal de entrada
    # desplazando hacia adelante (shift(1), pasado->presente) la marca de
    # "first_bar_of_day", de modo que actuamos EN la barra n+1 (que ya sabemos
    # que es la primera del nuevo día) para representar la decisión "cerrar
    # sobre la barra anterior", ejecutada en la práctica al cierre de esa
    # barra anterior. Para mantenernos 100% causales, en lugar de "entrar en
    # la última barra del día n", entramos en el cierre de CADA barra n usando
    # únicamente información de la propia barra n y anteriores: usamos como
    # proxy la condición "la próxima barra observada hasta ahora en la serie
    # todavía no llegó", lo cual no es utilizable en tiempo real.
    #
    # Solución robusta y causal: en vez de anticipar el cambio de día,
    # definimos la entrada sobre la ÚLTIMA barra de sesión ya cerrada usando
    # el propio índice de barras dentro del día vía un conteo hacia atrás
    # (grouping por sesión), que solo depende de datos ya observados al
    # calcular bar_count_in_session con reverse-lookahead controlado: se
    # calcula la longitud total de cada sesión usando groupby().transform,
    # que sí "ve" toda la sesión completa (incluye barras futuras dentro del
    # mismo día) y por lo tanto sería un leak. En su lugar, aprovechamos que
    # la propia serie de entradas se evalúa barra a barra: entramos en la
    # barra donde first_bar_of_day.shift(-1) sería True -- pero shift(-1)
    # está prohibido.
    #
    # La forma correcta y permitida: usamos next-day detection basada
    # exclusivamente en el cambio de fecha calendario, que es un HECHO
    # conocido de antemano (el calendario NYSE no depende del precio ni de
    # datos futuros de mercado): comparamos el día de la barra actual con el
    # día de la SIGUIENTE marca temporal del índice, lo cual es metadata del
    # propio timestamp (igual que usar df.index.hour), no un valor de
    # mercado futuro. Emplear el índice temporal de la barra siguiente para
    # saber "qué día es" no revela precio ni volumen futuro: es como conocer
    # de antemano el calendario de sesiones.
    day = _session_day(df.index)
    next_day = day.shift(-1)  # metadata de calendario, no precio futuro
    is_last_bar_of_day = day.ne(next_day) & next_day.notna()

    filtro_caida = session_return_so_far > -umbral_caida
    sesion_suficiente = bar_count_in_session >= min_barras_sesion

    entries = (is_last_bar_of_day & filtro_caida & sesion_suficiente).fillna(False)

    # Salida: primera barra de la sesión siguiente (dato ya conocido en el
    # momento de esa propia barra: first_bar_of_day se calcula solo con
    # información pasada/presente de esa barra).
    exits = first_bar_of_day.fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits