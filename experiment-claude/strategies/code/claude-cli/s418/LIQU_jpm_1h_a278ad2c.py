import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debil": (0.001, 0.02, "float"),
    "umbral_panico": (0.02, 0.1, "float"),
    "n_barras_extra": (0, 2, "int"),
}


def indicators(df, umbral_debil, umbral_panico, n_barras_extra):
    # Clave de día, derivada únicamente de la fecha de cada barra (no usa barras futuras).
    dias = pd.Series(df.index.date, index=df.index)

    # Posición de la barra dentro del día, contada solo con barras ya vistas (causal).
    bar_idx = df.groupby(dias).cumcount()

    # Apertura de la primera barra del día: ya ocurrió en el momento de cualquier barra posterior.
    day_open = df.groupby(dias)["open"].transform("first")
    ret_dia = df["close"] / day_open - 1.0

    # Rango intradía de cada barra y máximo acumulado SOLO con barras anteriores del mismo día
    # (shift(1) hacia atrás, nunca hacia adelante).
    rng = df["high"] - df["low"]
    cummax_incl = rng.groupby(dias).cummax()
    cummax_prior = cummax_incl.groupby(dias).shift(1)

    # Número de barras de CADA día (esto sí es un agregado del día completo), pero lo usamos
    # desplazado un día hacia atrás: la estimación de "barras totales de hoy" para cualquier
    # barra de hoy proviene del conteo del día anterior (ya cerrado), nunca del día actual.
    daily_count = df.groupby(dias).size().sort_index()
    prev_day_count = daily_count.shift(1)
    day_total_prev = dias.map(prev_day_count)

    out = pd.DataFrame(index=df.index)
    out["ret_dia"] = ret_dia
    out["rng"] = rng
    out["cummax_prior"] = cummax_prior
    out["bar_idx"] = bar_idx.astype(float)
    out["day_total_prev"] = day_total_prev
    return out


def generate_signals(df, umbral_debil, umbral_panico, n_barras_extra):
    ind = indicators(df, umbral_debil, umbral_panico, n_barras_extra)

    # "Es penúltima" se determina con el conteo de barras del día ANTERIOR (ya conocido)
    # comparado contra la posición acumulada de la barra actual dentro del día de hoy
    # (también conocida en el momento de la barra actual). No requiere saber cuántas
    # barras tendrá el día de hoy.
    tiene_referencia = ind["day_total_prev"].notna()
    es_penultima = tiene_referencia & (ind["bar_idx"] == (ind["day_total_prev"] - 2))

    rng_no_es_maxima = ind["cummax_prior"].notna() & (ind["rng"] < ind["cummax_prior"])

    dia_vendedor = ind["ret_dia"] < -umbral_debil
    no_panico = ind["ret_dia"] > -umbral_panico

    entries = es_penultima & dia_vendedor & no_panico & rng_no_es_maxima
    entries = entries.fillna(False).astype(bool)

    # Salida: cierre de la última barra de la sesión (1 barra después de la penúltima)
    # más n_barras_extra barras adicionales de la sesión siguiente. Como la entrada ocurre
    # siempre en la barra penúltima del día, el desplazamiento fijo (1 + n_barras_extra)
    # posiciones hacia adelante reproduce exactamente esa regla usando solo información
    # ya generada por la propia señal de entrada (desplazamiento causal hacia el futuro
    # de la salida, no al revés).
    offset = int(1 + n_barras_extra)
    exits = entries.shift(offset, fill_value=False).astype(bool)

    return entries, exits