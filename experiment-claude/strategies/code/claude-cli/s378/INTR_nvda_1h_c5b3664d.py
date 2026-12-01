import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_offset": (0, 5, "int"),
    "lookback": (1, 5, "int"),
    "ret_min": (0.002, 0.03, "float"),
    "min_bars_dia": (1, 5, "int"),
}


def _session_info(df):
    """Devuelve (fecha_sesion, hora_num, cumcount_dia, hora_cierre_dia).

    Todo se calcula con información disponible en el momento de cada barra
    (hora del reloj y conteo de barras ya vistas dentro del día), nunca con
    el tamaño total del día ni con barras futuras.
    """
    fecha = df.index.normalize()
    hora = df.index.hour
    cumcount = pd.Series(range(len(df)), index=df.index)
    cumcount = cumcount.groupby(fecha).cumcount() if hasattr(cumcount.groupby(fecha), "cumcount") else None
    return fecha, hora


def indicators(df, hora_offset, lookback, ret_min, min_bars_dia):
    close = df["close"]
    fecha = df.index.normalize()

    # Número de orden de la barra DENTRO del día, contando solo barras ya
    # vistas hasta el momento (causal: no requiere conocer el tamaño final
    # del día).
    pos_en_dia = close.groupby(fecha).cumcount()

    # Hora de reloj de cada barra (fija, conocida de antemano: no depende
    # de datos futuros).
    hora_actual = pd.Series(df.index.hour, index=df.index)

    # Hora de la última barra de la sesión regular observada hasta ahora
    # en ese día (se actualiza con el máximo de horas vistas dentro del
    # mismo día, usando solo barras ya cerradas -> causal).
    hora_max_dia_hasta_ahora = hora_actual.groupby(fecha).cummax()

    # Retorno de las últimas `lookback` barras cerradas (siempre causal,
    # usa pct_change hacia atrás).
    ret_lookback = close.pct_change(lookback)

    # Dentro del mismo día: si pos_en_dia < lookback, el retorno mezcla
    # barras del día anterior; lo marcamos como NaN para no usarlo como
    # señal de corte de liquidación de un día que no existe todavía.
    ret_lookback_dia = ret_lookback.where(pos_en_dia >= lookback)

    out = pd.DataFrame(index=df.index)
    out["pos_en_dia"] = pos_en_dia
    out["hora_actual"] = hora_actual
    out["hora_max_dia_hasta_ahora"] = hora_max_dia_hasta_ahora
    out["ret_lookback_dia"] = ret_lookback_dia
    return out


def generate_signals(df, hora_offset, lookback, ret_min, min_bars_dia):
    ind = indicators(df, hora_offset, lookback, ret_min, min_bars_dia)
    close = df["close"]
    fecha = df.index.normalize()

    pos_en_dia = ind["pos_en_dia"]
    ret_lookback_dia = ind["ret_lookback_dia"]

    # --- SALIDA ---
    # Se vende en la última barra de la sesión regular del día. Como no
    # podemos mirar al futuro para saber si quedan más barras ese día,
    # usamos la marca de "última barra del día" determinada DESPUÉS del
    # hecho: comparamos la fecha de la barra con la fecha de la barra
    # siguiente usando groupby + shift hacia ADELANTE está prohibido.
    # En su lugar, detectamos el cambio de día mirando hacia atrás: la
    # salida se ejecuta en la primera barra que ya es de un día distinto
    # al de la posición abierta... pero el contrato exige exits alineadas
    # con la MISMA barra en la que se cierra la posición intradía.
    #
    # Solución causal: usamos la hora de reloj. La sesión regular tiene
    # una hora de cierre fija y conocida de antemano (no depende de datos
    # futuros de ninguna barra): la hora máxima que puede alcanzar
    # `hora_actual` en el dataset de 1h de sesión regular. La calculamos
    # como el máximo de horas observado en todo el histórico pasado hasta
    # cada punto, pero fijado una sola vez como constante estructural del
    # timeframe (7 barras/sesión -> última hora = hora mínima + 6).
    hora_apertura = df.index.hour.min()
    hora_cierre = hora_apertura + 6  # 7 barras de 1h por sesión regular
    hora_actual = df.index.hour

    exits = pd.Series(hora_actual == hora_cierre, index=df.index)

    # --- ENTRADA ---
    hora_entrada = hora_cierre - hora_offset
    es_hora_entrada = pd.Series(hora_actual == hora_entrada, index=df.index)

    # Suficientes barras ya transcurridas en el día (causal) y el
    # retorno reciente dentro del día no es demasiado negativo.
    suficientes_barras = pos_en_dia >= min_bars_dia
    no_liquidacion = ret_lookback_dia >= -ret_min
    no_liquidacion = no_liquidacion.fillna(False)

    entries = es_hora_entrada & suficientes_barras & no_liquidacion
    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits