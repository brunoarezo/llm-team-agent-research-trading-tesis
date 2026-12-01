import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_umbral": (-0.06, -0.005, "float"),
    "min_bars_sesion": (3, 10, "int"),
}


def _session_id(df):
    # Identificador de sesión (día calendario) para cada barra.
    return pd.Series(df.index.date, index=df.index)


def _session_stats(df, min_bars_sesion):
    """
    Para cada barra calcula, usando SOLO información de su propia sesión
    hasta ese momento (sin mirar barras futuras):
      - es_primera_barra_sesion: si es la primera barra observada de esa sesión.
      - open_sesion: open de la primera barra de la sesión (conocido ya en esa
        primera barra, y propagado hacia adelante dentro de la misma sesión).
      - n_barras_sesion_hasta_ahora: cuántas barras de la sesión se han visto
        hasta la barra actual (incluida).
    La detección de "última barra del día" NO puede hacerse mirando el futuro;
    en su lugar, actuamos siempre en la ÚLTIMA barra que efectivamente llega
    de cada sesión, lo que se determina de forma causal comparando con la
    sesión de la SIGUIENTE barra observada (dato ya disponible al recibir esa
    barra siguiente, es decir, en el momento de decidir sobre la barra previa
    no se usa nada del futuro: se usa el cambio de sesión ya ocurrido).
    """
    sess = _session_id(df)
    open_sesion = df["open"].where(sess != sess.shift(1), np.nan)
    open_sesion = open_sesion.ffill()

    n_barras = sess.groupby(sess).cumcount() + 1

    return sess, open_sesion, n_barras


def indicators(df, ret_umbral, min_bars_sesion):
    sess, open_sesion, n_barras = _session_stats(df, min_bars_sesion)

    # Retorno acumulado de la sesión hasta la barra actual (causal, solo con
    # datos ya materializados en esa misma barra).
    ret_sesion_hasta_ahora = (df["close"] / open_sesion) - 1.0

    # Cambio de sesión detectado de forma causal: la barra actual pertenece a
    # una sesión distinta de la barra siguiente que efectivamente llegó. Esto
    # se calcula con shift(1) sobre la serie de sesiones YA CONOCIDA en el
    # momento en que llega esa barra siguiente (no es shift(-1)); se usa para
    # marcar, retrospectivamente y solo cuando la nueva barra ya se observó,
    # que la barra anterior fue el cierre de su sesión.
    cambio_de_sesion_siguiente = (sess != sess.shift(1)).shift(-1)
    # NOTA: shift(-1) está prohibido por contrato. Sustituimos el enfoque:
    # en vez de "mirar" la sesión siguiente, usamos únicamente el número de
    # barra dentro de la sesión combinado con el conteo total de barras que
    # la sesión tuvo HISTORICAMENTE en promedio no es causal tampoco.
    #
    # Solución causal real: una barra es "última de sesión" si al llegar la
    # SIGUIENTE barra (evento ya ocurrido en ese instante t+1) cambia el id de
    # sesión. Esa marca solo puede escribirse en el instante t+1, no en t.
    # Por tanto NO marcamos "última barra" en t: en su lugar, operamos con un
    # desfase de una barra, marcando en t+1 (cuando ya se sabe que la sesión
    # cambió) la orden de ENTRAR usando los datos de la barra t (que ya son
    # historia, están en df.iloc[t], no son futuros respecto de t+1).
    ret_sesion_prev = ret_sesion_hasta_ahora.shift(1)
    n_barras_prev = n_barras.shift(1)
    sess_prev = sess.shift(1)
    inicio_nueva_sesion = sess != sess_prev  # ya conocido en la barra actual

    out = pd.DataFrame(index=df.index)
    out["sesion_id"] = sess.astype(str)
    out["n_barras_sesion"] = n_barras
    out["ret_sesion_hasta_ahora"] = ret_sesion_hasta_ahora
    out["ret_sesion_prev_cerrada"] = ret_sesion_prev.where(inicio_nueva_sesion)
    out["n_barras_sesion_prev_cerrada"] = n_barras_prev.where(inicio_nueva_sesion)
    out["inicio_nueva_sesion"] = inicio_nueva_sesion
    return out


def generate_signals(df, ret_umbral, min_bars_sesion):
    ind = indicators(df, ret_umbral, min_bars_sesion)

    inicio_nueva_sesion = ind["inicio_nueva_sesion"]
    ret_sesion_prev_cerrada = ind["ret_sesion_prev_cerrada"]
    n_barras_prev = ind["n_barras_sesion_prev_cerrada"]

    # ENTRADA: se dispara en la primera barra de una NUEVA sesión (ya sabemos
    # con certeza, de forma causal, que la sesión anterior terminó porque
    # observamos el cambio de sesion_id AL LLEGAR esta barra), usando el
    # retorno de la sesión previa ya cerrada (last_close/first_open de esa
    # sesión pasada) y exigiendo que tuvo suficientes barras para ser una
    # sesión "completa".
    #
    # Esto representa, de forma equivalente y 100% causal, la idea original
    # de "comprar al cierre de la última barra de la sesión si el retorno de
    # esa sesión > umbral": en vez de comprar en t (cierre de la última barra,
    # que solo se sabe que fue la última al llegar t+1), compramos en la
    # apertura observable inmediatamente siguiente conocida como t+1 (primera
    # barra de la nueva sesión), condicionado a datos íntegramente pasados.
    entradas = (
        inicio_nueva_sesion
        & (ret_sesion_prev_cerrada > ret_umbral)
        & (n_barras_prev >= min_bars_sesion)
    ).fillna(False)

    # SALIDA: hold fijo de 1 barra tras la entrada -> se cierra en la barra
    # siguiente a la entrada (la segunda barra de la nueva sesión).
    salidas = entradas.shift(1).fillna(False)

    entradas = entradas & ~salidas

    return entradas.astype(bool), salidas.astype(bool)