import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras_apertura": (1, 4, "int"),
    "n_dias": (10, 80, "int"),
    "p_umbral": (5, 40, "float"),
    "mult_rango": (1.0, 3.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, n_barras_apertura, n_dias, p_umbral, mult_rango, hold_bars):
    n_barras_apertura = int(round(n_barras_apertura))
    n_dias = int(round(n_dias))
    hold_bars = int(round(hold_bars))

    sess = _session_id(df.index)
    bar_pos = sess.groupby(sess).cumcount()

    open_px = df["open"]
    close_px = df["close"]
    high_px = df["high"]
    low_px = df["low"]

    # Marca la barra de cierre del primer tramo (bar_pos == n_barras_apertura - 1)
    es_cierre_tramo = (bar_pos == (n_barras_apertura - 1))

    # Por sesión: precio de apertura de la sesión (primera barra) y datos acumulados del tramo
    sess_open = open_px.groupby(sess).transform("first")

    # Rango acumulado alto-bajo del tramo hasta la barra actual, dentro de la sesión
    roll_high_sess = high_px.groupby(sess).cummax()
    roll_low_sess = low_px.groupby(sess).cummin()

    r_apertura_raw = (close_px - sess_open) / sess_open
    rango_tramo_raw = (roll_high_sess - roll_low_sess) / sess_open

    # Solo definimos el valor en la barra de cierre del tramo; en el resto, NaN
    r_apertura = pd.Series(np.where(es_cierre_tramo, r_apertura_raw, np.nan), index=df.index)
    rango_tramo = pd.Series(np.where(es_cierre_tramo, rango_tramo_raw, np.nan), index=df.index)

    # Serie "por evento de cierre de tramo": forward-filled para poder hacer rolling causal
    # sobre valores pasados ya conocidos (sin usar el valor del día actual en su propio umbral).
    r_apertura_ffill = r_apertura.ffill()
    rango_tramo_ffill = rango_tramo.ffill()

    # Desplazamos un evento para excluir el valor de la sesión actual del cálculo del umbral.
    r_apertura_prev = r_apertura_ffill.shift(1)
    rango_tramo_prev = rango_tramo_ffill.shift(1)

    # Rolling causal sobre los valores previos (cada cambio de valor == una sesión cerrada).
    # Usamos min_periods para evitar resultados espurios al inicio.
    percentil_umbral = r_apertura_prev.rolling(n_dias, min_periods=max(5, n_dias // 3)).quantile(
        p_umbral / 100.0
    )
    rango_medio_prev = rango_tramo_prev.rolling(n_dias, min_periods=max(5, n_dias // 3)).mean()

    out = pd.DataFrame(index=df.index)
    out["r_apertura"] = r_apertura
    out["rango_tramo"] = rango_tramo
    out["percentil_umbral"] = percentil_umbral
    out["rango_medio_prev"] = rango_medio_prev
    out["es_cierre_tramo"] = es_cierre_tramo
    out["bar_pos"] = bar_pos
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, n_barras_apertura, n_dias, p_umbral, mult_rango, hold_bars):
    n_barras_apertura = int(round(n_barras_apertura))
    hold_bars = int(round(hold_bars))

    ind = indicators(df, n_barras_apertura, n_dias, p_umbral, mult_rango, hold_bars)

    sess = _session_id(df.index)
    bar_pos = ind["bar_pos"]
    sess_len = sess.groupby(sess).transform("count")
    es_ultima_barra_sesion = (bar_pos == (sess_len - 1))

    es_cierre_tramo = ind["es_cierre_tramo"]
    cond_umbral = ind["r_apertura"] < ind["percentil_umbral"]
    cond_rango = ind["rango_tramo"] <= (mult_rango * ind["rango_medio_prev"])

    entries_signal = es_cierre_tramo & cond_umbral & cond_rango
    entries_signal = entries_signal.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries_signal.values)[0]
    n = len(df)

    for i in entry_idx:
        entries.iloc[i] = True
        # Buscar salida: hold_bars barras después, o última barra de la sesión, lo que
        # ocurra primero. Como no abrimos overnight, nunca cruzamos más allá del fin de sesión.
        target_j = min(i + hold_bars, n - 1)
        # Recorremos desde i+1 hasta target_j buscando si hay una barra de fin de sesión antes.
        j = i + 1
        exit_j = target_j
        while j <= target_j:
            if es_ultima_barra_sesion.iloc[j]:
                exit_j = j
                break
            j += 1
        exit_j = min(exit_j, n - 1)
        exits.iloc[exit_j] = True

    return entries, exits