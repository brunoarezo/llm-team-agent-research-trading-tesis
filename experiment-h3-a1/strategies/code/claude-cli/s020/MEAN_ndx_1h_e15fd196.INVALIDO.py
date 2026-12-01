import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (0.003, 0.05, "float"),   # caida acumulada intradia minima vs cierre previo (fraccion, ej 0.015 = 1.5%)
    "n_largo": (50, 300, "int"),              # periodo de la SMA de tendencia de fondo
    "hold_max": (5, 60, "int"),               # barras maximas en posicion
}


def _session_id(df):
    # Identificador de sesion (fecha calendario) para cada barra, sin depender
    # de una frecuencia regular del indice (evita NullFrequencyError).
    return pd.Series(df.index.normalize(), index=df.index)


def _prev_session_close(df, sess):
    # Ultimo cierre de cada sesion, ya cerrada.
    daily_last_close = df["close"].groupby(sess).last()
    # Shift entero (por posicion), no por frecuencia de tiempo -> no requiere
    # freq en el indice y no usa informacion futura: para la sesion D usa el
    # cierre de la sesion D-1, que ya esta completamente formado.
    prev_day_close = daily_last_close.shift(1)
    # Mapear el cierre de la sesion previa a cada barra de la sesion actual.
    prev_close = sess.map(prev_day_close)
    return prev_close


def indicators(df, umbral_caida, n_largo, hold_max):
    sess = _session_id(df)
    prev_close = _prev_session_close(df, sess)

    cum_ret = df["close"] / prev_close - 1.0

    sma_largo = df["close"].rolling(window=n_largo, min_periods=n_largo).mean()

    # Primera barra de cada sesion (solo mira hacia atras: shift(1) es pasado).
    is_new_session = sess.ne(sess.shift(1))

    out = pd.DataFrame(index=df.index)
    out["prev_close"] = prev_close
    out["cum_ret"] = cum_ret
    out["sma_largo"] = sma_largo
    out["is_new_session"] = is_new_session.astype(float)
    out["umbral_caida"] = umbral_caida
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, umbral_caida, n_largo, hold_max):
    sess = _session_id(df)
    prev_close = _prev_session_close(df, sess)

    cum_ret = df["close"] / prev_close - 1.0
    sma_largo = df["close"].rolling(window=n_largo, min_periods=n_largo).mean()

    is_new_session = sess.ne(sess.shift(1))

    # Entrada: caida acumulada intradia (contra el cierre de la sesion
    # previa, ya conocido) superior al umbral, con filtro de tendencia
    # alcista de fondo.
    entries = (cum_ret < -umbral_caida) & (df["close"] > sma_largo)
    entries = entries.fillna(False)

    # Salida 1: recuperacion del cierre de la sesion previa.
    exit_recovery = df["close"] >= prev_close
    exit_recovery = exit_recovery.fillna(False)

    # Salida 2: proxy causal de "cierre de la sesion en curso". No se puede
    # saber si la barra actual es la ultima de la sesion sin mirar la barra
    # siguiente (shift(-1) esta prohibido), asi que se cierra la posicion en
    # la primera barra de la sesion siguiente (is_new_session), que solo usa
    # informacion pasada (shift(1)).
    exit_session_end = is_new_session.fillna(False)

    # Salida 3: limite de barras en posicion. Se cuenta causalmente el
    # numero de barras transcurridas desde la ultima señal de entrada usando
    # un identificador de "bloque de operacion" (cumsum de entradas) y un
    # conteo acumulado dentro de cada bloque, sin usar datos futuros.
    trade_block = entries.cumsum()
    bars_since_entry = df.groupby(trade_block).cumcount()
    exit_hold_max = (trade_block > 0) & (bars_since_entry >= hold_max)

    exits = exit_recovery | exit_session_end | exit_hold_max
    exits = exits.fillna(False)

    return entries, exits