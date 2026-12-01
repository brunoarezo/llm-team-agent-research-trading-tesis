import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (6, 16, "int"),
    "umbral_debil": (0.1, 2.0, "float"),
    "rango_mult": (0.5, 3.0, "float"),
    "hold_bars": (1, 12, "int"),
    "ventana_max": (1, 12, "int"),
}


def indicators(df, hora_entrada, umbral_debil, rango_mult, hold_bars, ventana_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # identificador de dia calendario (usa solo la fecha, no rompe causalidad)
    day = pd.Series(df.index.normalize(), index=df.index)

    # cierre de la primera barra de cada dia: una vez que esa barra cierra,
    # el valor queda fijo para el resto del dia (causal)
    day_first_close = close.groupby(day).transform("first")

    # retorno acumulado de cada barra respecto al cierre de la primera barra del dia
    ret_since_open = close / day_first_close - 1.0

    # rango de cada barra y su media movil (trailing) de 20 barras
    rng = high - low
    avg_rng20 = rng.rolling(20, min_periods=20).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    bar_idx_in_day = df.groupby(day).cumcount()
    same_day_as_prev = (day == day.shift(1)).astype(int)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["ret_since_open"] = ret_since_open
    out["prev_ret_since_open"] = ret_since_open.shift(1)
    out["rng"] = rng
    out["avg_rng20"] = avg_rng20
    out["prev_rng"] = rng.shift(1)
    out["prev_avg_rng20"] = avg_rng20.shift(1)
    out["bar_idx_in_day"] = bar_idx_in_day
    out["same_day_as_prev"] = same_day_as_prev
    return out


def generate_signals(df, hora_entrada, umbral_debil, rango_mult, hold_bars, ventana_max):
    ind = indicators(df, hora_entrada, umbral_debil, rango_mult, hold_bars, ventana_max)

    hora_objetivo = int(hora_entrada) % 24

    en_hora_entrada = ind["hour"] == hora_objetivo
    no_es_primera_barra_dia = ind["bar_idx_in_day"] > 0
    mismo_dia_que_anterior = ind["same_day_as_prev"] == 1

    # arranque debil: la barra anterior (ya cerrada) acumula una caida
    # mayor al umbral desde el cierre de la primera barra del dia
    arranque_debil = ind["prev_ret_since_open"] < -(umbral_debil / 100.0)

    # la barra anterior no tuvo un rango anormalmente amplio
    rango_contenido = ind["prev_rng"] <= (rango_mult * ind["prev_avg_rng20"])

    entries = (
        en_hora_entrada
        & no_es_primera_barra_dia
        & mismo_dia_que_anterior
        & arranque_debil
        & rango_contenido
    )
    entries = entries.fillna(False)

    hold_bars_i = int(hold_bars)
    ventana_max_i = int(ventana_max)

    # salida tras hold_bars barras desde la entrada, o al llegar a la barra
    # hora_entrada + ventana_max, lo que ocurra antes (union de ambas señales:
    # la primera en dispararse cierra la posicion, la segunda queda sin efecto)
    exit_by_hold = entries.shift(hold_bars_i, fill_value=False)
    exit_by_window = entries.shift(ventana_max_i, fill_value=False)

    exits = (exit_by_hold | exit_by_window).fillna(False)

    return entries, exits