import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_range": (10, 60, "int"),      # ventana para el rango high/low que define el decil de euforia
    "q_decile": (0.5, 0.98, "float"),  # cuantil del rango por debajo del cual se permite comprar
    "n_atr": (5, 30, "int"),         # ventana del ATR usado para el stop
    "atr_mult": (0.5, 5.0, "float"), # multiplo de ATR para la distancia del stop
}


def indicators(df, n_range, q_decile, n_atr, atr_mult):
    idx = df.index

    # --- Detección de sesión, 100% causal (solo barra actual y pasadas) ---
    hour = pd.Series(idx.hour, index=idx).astype(float)
    date = pd.Series(idx.normalize(), index=idx)

    # Primera barra de una nueva sesión: compara la fecha de la barra actual
    # con la de la barra ANTERIOR (shift(1) hacia atrás). No usa nada futuro.
    is_new_session = date.ne(date.shift(1))

    # Cuando arranca una nueva sesión, la hora de la barra INMEDIATAMENTE
    # ANTERIOR (ya cerrada) es la hora de cierre observada de la sesión que
    # acaba de terminar. Propagamos ese valor hacia adelante (ffill, solo
    # pasado) para tener, en cada barra, la "hora de cierre habitual" tal
    # como se ha observado en sesiones YA completadas.
    last_hour_prev_session = hour.shift(1).where(is_new_session).ffill()

    # Una barra se considera "última de sesión" si su propia hora coincide
    # con esa hora de cierre habitual (aprendida de sesiones pasadas) y no
    # es ella misma el arranque de una sesión nueva. Todo depende solo de
    # la barra actual y de barras estrictamente anteriores.
    is_last_session_bar = ((hour == last_hour_prev_session) & (~is_new_session)).fillna(False)

    # --- Filtro de "no comprar en euforia": rango de las últimas n_range barras ---
    rolling_low = df["low"].rolling(n_range, min_periods=n_range).min()
    rolling_high = df["high"].rolling(n_range, min_periods=n_range).max()
    rng = rolling_high - rolling_low
    decile_threshold = rolling_low + q_decile * rng

    # --- ATR causal para el stop ---
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    not_euphoric = (df["close"] < decile_threshold).fillna(False)
    entry_raw = (is_last_session_bar & not_euphoric).fillna(False)

    # Precio y ATR "de entrada": se fijan en la barra de entrada y se
    # propagan hacia adelante (ffill, solo pasado) hasta la siguiente entrada.
    entry_price = df["close"].where(entry_raw).ffill()
    atr_at_entry = atr.where(entry_raw).ffill()
    stop_level = entry_price - atr_mult * atr_at_entry

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["is_new_session"] = is_new_session.astype(int)
    out["is_last_session_bar"] = is_last_session_bar.astype(int)
    out["rolling_low"] = rolling_low
    out["rolling_high"] = rolling_high
    out["decile_threshold"] = decile_threshold
    out["atr"] = atr
    out["entry_price"] = entry_price
    out["stop_level"] = stop_level
    return out


def generate_signals(df, n_range, q_decile, n_atr, atr_mult):
    ind = indicators(df, n_range, q_decile, n_atr, atr_mult)

    is_new_session = ind["is_new_session"].astype(bool)
    is_last_session_bar = ind["is_last_session_bar"].astype(bool)
    not_euphoric = (df["close"] < ind["decile_threshold"]).fillna(False)

    # Entrada: última barra de la sesión americana (definida causalmente
    # arriba) y cierre por debajo del decil superior del rango reciente.
    entries = (is_last_session_bar & not_euphoric).fillna(False).astype(bool)

    # Stop por ATR: se compara el low de cada barra posterior a la entrada
    # con el nivel de stop calculado a partir del precio y ATR de esa
    # entrada (ambos ya conocidos en el momento de cada barra).
    stop_hit = (df["low"] < ind["stop_level"]) & (~entries)
    stop_hit = stop_hit.fillna(False)

    # Salida: cierre en la primera barra de la sesión siguiente, o antes
    # si se toca el stop de ATR.
    exits = (is_new_session | stop_hit).fillna(False).astype(bool)

    return entries, exits