import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_open": (0.25, 2.0, "float"),
    "w_sigma": (20, 200, "int"),
    "frac_rango": (0.2, 0.65, "float"),
}


def _session_structure(df):
    """Devuelve claves de sesion (fecha) y posicion de barra dentro de la
    sesion, calculadas solo con informacion ya cerrada (barras pasadas y
    actual), sin mirar hacia adelante."""
    date_key = pd.Series(df.index.date, index=df.index)
    bar_in_session = date_key.groupby(date_key).cumcount()
    return date_key, bar_in_session


def indicators(df, k_open, w_sigma, frac_rango):
    date_key, bar_in_session = _session_structure(df)

    # Valores de la barra de apertura de cada sesion (bar_in_session == 0),
    # propagados (transform 'first') a las barras siguientes de la MISMA
    # sesion: esas barras siempre ocurren despues, cronologicamente, de la
    # barra de apertura, asi que no hay informacion futura involucrada.
    open_open = df["open"].groupby(date_key).transform("first")
    open_high = df["high"].groupby(date_key).transform("first")
    open_low = df["low"].groupby(date_key).transform("first")
    open_close = df["close"].groupby(date_key).transform("first")

    open_ret = (open_close - open_open) / open_open.replace(0, np.nan)

    rng = (open_high - open_low).replace(0, np.nan)
    range_frac = (open_close - open_low) / rng
    range_frac = range_frac.fillna(0.5)

    # Serie de retornos de apertura, UNA observacion por sesion (solo en las
    # filas que son la barra de apertura). La volatilidad se calcula con una
    # ventana de w_sigma sesiones y se desplaza un periodo (shift(1), hacia
    # atras) para no usar el propio retorno de la sesion actual al medir su
    # propia sigma: solo sesiones previas ya cerradas.
    open_mask = bar_in_session == 0
    open_ret_sessions = open_ret[open_mask]
    min_p = max(5, int(w_sigma) // 3)
    sigma_sessions = open_ret_sessions.rolling(
        window=int(w_sigma), min_periods=min_p
    ).std().shift(1)

    # Se reindexa a la grilla completa de 2h y se propaga hacia adelante
    # (ffill): cada barra intradia solo recibe el valor de sigma calculado
    # con sesiones ya finalizadas antes de ella, nunca con datos futuros.
    sigma_hist = sigma_sessions.reindex(df.index).ffill()

    out = pd.DataFrame(
        {
            "bar_in_session": bar_in_session.astype(float),
            "open_ret": open_ret,
            "sigma_hist": sigma_hist,
            "range_frac": range_frac,
            "open_open": open_open,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_open, w_sigma, frac_rango):
    ind = indicators(df, k_open, w_sigma, frac_rango)

    bar_in_session = ind["bar_in_session"]
    open_ret = ind["open_ret"]
    sigma_hist = ind["sigma_hist"]
    range_frac = ind["range_frac"]
    open_open = ind["open_open"]

    # Entrada: al cierre de la 2da barra de la sesion (18:00, "segundo
    # bloque"), si el retorno de la barra de apertura fue suficientemente
    # negativo frente a su propia volatilidad historica, y el cierre de esa
    # barra de apertura quedo en la fraccion inferior de su propio rango.
    entry_bar = bar_in_session == 1

    cond_a = (open_ret < (-float(k_open) * sigma_hist)).fillna(False)
    cond_b = (range_frac <= float(frac_rango)).fillna(False)

    entries = (entry_bar & cond_a & cond_b).fillna(False)

    # Salida estructural: numero FIJO de barras despues de la entrada, igual
    # a las barras restantes hasta la ultima barra de la sesion de 5 barras
    # (apertura=0, entrada=1, ..., ultima=4 -> 3 barras despues de la
    # entrada). Se construye desplazando la propia senal de entrada hacia
    # ADELANTE en el tiempo con shift(+n) (nunca shift negativo): el valor
    # en la barra t es el que tenia "entries" n barras atras, por lo que
    # solo usa informacion ya conocida en el pasado de esa barra.
    EXIT_OFFSET_BARS = 3
    structural_exit = entries.shift(EXIT_OFFSET_BARS).fillna(False).astype(bool)

    # Salida anticipada: si el cierre de una barra intermedia (posterior a
    # la de entrada) ya supera la apertura de la barra de las 16:00, la
    # concesion de precio se devolvio por completo. open_open es el precio
    # de apertura de la sesion, ya conocido desde que cerro esa primera
    # barra; close es el de la barra actual. No hay informacion futura.
    early_exit = ((bar_in_session >= 2) & (df["close"] > open_open)).fillna(False)

    exits = (structural_exit | early_exit).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits