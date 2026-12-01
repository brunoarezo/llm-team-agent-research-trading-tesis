import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_caida": (0.2, 3.0, "float"),   # caida minima intradia (multiplos de ATR/precio)
    "n_atr": (5, 60, "int"),               # ventana (en barras) para el ATR de normalizacion
    "close_hour": (13, 17, "int"),         # hora (reloj) de la barra que se considera el cierre de sesion regular
    "quartil": (0.1, 0.45, "float"),       # fraccion superior del rango intradia acumulado que define "cierre debil"
    "hold_bars": (1, 8, "int"),            # barras de holding tras la entrada
}


def _session_id(df):
    # Identificador de sesion causal: solo depende de la fecha de cada timestamp,
    # nunca de barras futuras.
    idx = df.index
    if hasattr(idx, "normalize"):
        return idx.normalize()
    return pd.Series(idx, index=idx).dt.floor("D")


def indicators(df, umbral_caida, n_atr, close_hour, quartil, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    session = _session_id(df)
    sess_group = pd.Series(session, index=df.index)

    # Apertura de la sesion en curso: transform('first') solo usa la PRIMERA barra
    # del grupo, que siempre ocurre antes (o es) la barra actual -> causal, no future leak.
    session_open = open_.groupby(sess_group).transform("first")

    # Rango intradia ACUMULADO hasta la barra actual (cummax/cummin), no el rango final.
    cum_high = high.groupby(sess_group).cummax()
    cum_low = low.groupby(sess_group).cummin()

    # ATR causal (rolling estandar, ventana termina en la barra actual, usa solo pasado).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_frac = atr / close

    # Marcado de barras "ultima" y "penultima" de la sesion via hora de reloj FIJA
    # (conocida de antemano por el horario de mercado), nunca via shift(-1) ni
    # agregados de grupo que miren hacia adelante.
    hour = pd.Series(df.index, index=df.index)
    hour = pd.Index(df.index).hour
    hour = pd.Series(hour, index=df.index)

    is_last_bar = hour == close_hour
    is_penultimate_bar = hour == (close_hour - 1)

    # Retorno intradia EXCLUYENDO el gap de apertura: close actual / open de sesion - 1.
    ret_intra = close / session_open - 1.0

    # Nivel del cuartil inferior del rango acumulado.
    range_acum = (cum_high - cum_low)
    quartile_level = cum_low + quartil * range_acum

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["cum_high"] = cum_high
    out["cum_low"] = cum_low
    out["atr"] = atr
    out["atr_frac"] = atr_frac
    out["ret_intra"] = ret_intra
    out["quartile_level"] = quartile_level
    out["is_last_bar"] = is_last_bar.astype(float)
    out["is_penultimate_bar"] = is_penultimate_bar.astype(float)
    out["drop_threshold"] = -umbral_caida * atr_frac
    return out


def generate_signals(df, umbral_caida, n_atr, close_hour, quartil, hold_bars):
    ind = indicators(df, umbral_caida, n_atr, close_hour, quartil, hold_bars)

    close = df["close"]

    is_last_bar = ind["is_last_bar"] > 0.5
    is_penultimate_bar = ind["is_penultimate_bar"] > 0.5

    # Condicion evaluada EN la barra penultima (ya cerrada), usando solo datos
    # conocidos hasta ese instante.
    fall_condition = ind["ret_intra"] < ind["drop_threshold"]
    weak_close_condition = close <= ind["quartile_level"]

    signal_at_penultimate = (
        is_penultimate_bar & fall_condition & weak_close_condition
    ).fillna(False)

    # La entrada se ejecuta en la APERTURA de la barra siguiente (la ultima de la
    # sesion). shift(1) mueve la senal UNA barra hacia el futuro respecto de cuando
    # se genero (de la penultima a la ultima), es decir, usa solo informacion pasada
    # respecto de la barra en la que se actua -> no hay lookahead.
    signal_ready = signal_at_penultimate.shift(1).fillna(False)

    entries = (is_last_bar & signal_ready).fillna(False)

    # Salida tras hold_bars barras desde la entrada: shift positivo solo mira hacia
    # atras (barras ya ocurridas), por lo que es causal.
    exits = entries.shift(hold_bars).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits