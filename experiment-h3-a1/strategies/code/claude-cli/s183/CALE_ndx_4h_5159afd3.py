import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: Prima de tenencia del cierre del miércoles al cierre del jueves
# en NDX, con filtro de debilidad previa.
#
# Nota sobre el diseño anti-look-ahead:
# No es posible identificar de forma causal "la última barra 4h del
# miércoles" en el instante en que ocurre (para saberlo con certeza habría
# que mirar si existe o no una barra posterior ese mismo día, lo cual es
# información futura). La única forma causal de anclar la operación al
# cierre del miércoles es reconocer el evento en la PRIMERA barra que ya
# pertenece al jueves (dow pasa de 2 a 3): en ese instante el cierre, el
# retorno acumulado y la media móvil de la barra ANTERIOR (shift(1), es
# decir la última barra ya cerrada del miércoles) son datos 100% pasados y
# conocidos. Lo mismo se aplica a la salida: se ancla en la primera barra
# del viernes, usando el cierre ya conocido de la última barra del jueves.
# Así se preserva la intención de la idea (entrar tras el cierre débil del
# miércoles, salir tras el cierre del jueves) sin usar shift(-1), sin
# groupby/transform que miren dentro del mismo grupo hacia el futuro, y sin
# estadísticos calculados sobre la serie completa.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_retorno": (2, 15, "int"),   # barras (martes+miércoles) para el retorno acumulado previo
    "m_sma": (5, 30, "int"),       # periodo de la media móvil corta de referencia
    "h_stop": (2, 20, "int"),      # salida temporal máxima en barras desde la entrada
}


def indicators(df, n_retorno, m_sma, h_stop):
    close = df["close"]

    # Día de la semana de cada barra (0=lunes ... 4=viernes), y fecha (sin hora)
    dow = pd.Series(df.index.dayofweek, index=df.index)
    date = pd.Series(df.index.normalize(), index=df.index)

    # Barra que inicia un día nuevo: comparación con la barra ANTERIOR (causal)
    new_day = date.ne(date.shift(1))
    prev_dow = dow.shift(1)

    # Retorno acumulado de las últimas n_retorno barras y media móvil corta,
    # ambos calculados solo con datos hasta la barra actual.
    cum_return = close / close.shift(n_retorno) - 1.0
    sma = close.rolling(window=m_sma, min_periods=m_sma).mean()

    # Evento "primera barra del jueves precedida por una barra de miércoles":
    # en ese instante, la barra anterior (shift(1)) ES la última barra
    # cerrada del miércoles -> dato ya pasado, sin fuga.
    entry_trigger_bar = new_day & (dow == 3) & (prev_dow == 2)

    # Evento "primera barra del viernes precedida por una barra de jueves":
    # ancla causal para el cierre de la última barra del jueves.
    exit_trigger_bar = new_day & (dow == 4) & (prev_dow == 3)

    cum_return_prev = cum_return.shift(1)
    close_prev = close.shift(1)
    sma_prev = sma.shift(1)

    weak_prior = (cum_return_prev < 0.0) & (close_prev < sma_prev)
    weak_prior = weak_prior.fillna(False)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["cum_return"] = cum_return
    out["sma"] = sma
    out["close_vs_sma"] = close - sma
    out["cum_return_prev"] = cum_return_prev
    out["close_prev"] = close_prev
    out["sma_prev"] = sma_prev
    out["entry_trigger_bar"] = entry_trigger_bar.astype(bool)
    out["exit_trigger_bar"] = exit_trigger_bar.astype(bool)
    out["weak_prior"] = weak_prior.astype(bool)
    return out


def generate_signals(df, n_retorno, m_sma, h_stop):
    ind = indicators(df, n_retorno, m_sma, h_stop)

    entries = (ind["entry_trigger_bar"] & ind["weak_prior"]).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    idx_arr = np.arange(n)

    # Posición (índice entero) de la última entrada conocida hasta cada
    # barra, propagada solo hacia adelante (ffill) desde eventos pasados:
    # totalmente causal, no usa información de barras futuras.
    entry_pos_raw = np.where(entries.values, idx_arr.astype(float), np.nan)
    entry_pos = pd.Series(entry_pos_raw, index=df.index).ffill()

    has_open_entry = entry_pos.notna()
    bars_since_entry = idx_arr - entry_pos.values  # NaN donde aún no hubo entrada

    time_stop = pd.Series(
        np.where(has_open_entry.values, bars_since_entry >= h_stop, False),
        index=df.index,
    )

    exits = (ind["exit_trigger_bar"].fillna(False) | time_stop) & has_open_entry
    exits = exits.astype(bool)

    return entries, exits