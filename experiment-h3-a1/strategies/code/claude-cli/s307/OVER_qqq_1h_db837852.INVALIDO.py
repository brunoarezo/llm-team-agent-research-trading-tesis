import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: prima de riesgo overnight en QQQ (1h)
#
# Entrada: en la ultima barra horaria de la sesion regular (aproximada por
# hora de reloj, sin mirar la barra siguiente) si el retorno de la sesion en
# curso es negativo/por debajo de un umbral y la volatilidad reciente es baja
# respecto a su historia.
#
# Salida: al cierre de la barra "hold_bars" siguiente (cronologicamente, ya
# que la serie no tiene barras durante el hueco nocturno, la barra siguiente
# a la de entrada ya es la primera barra de la sesion siguiente), con una
# salida forzosa adicional tras "max_bars" barras.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ret_max": (-0.03, 0.03, "float"),
    "vol_n": (5, 60, "int"),
    "vol_pct": (0.5, 0.95, "float"),
    "hold_bars": (1, 10, "int"),
    "max_bars": (1, 30, "int"),
}

# Hora (reloj, formato 24h) de la ultima barra horaria de la sesion regular
# de NYSE/Nasdaq (barra que arranca a las 15:00 y cierra a las 16:00, cierre
# de mercado). Es un dato calendario fijo de la propia barra, no depende de
# ninguna barra futura.
_CLOSE_HOUR = 15


def _session_id(df):
    # Identificador de sesion (dia calendario) de cada barra. Solo usa el
    # propio timestamp de la barra.
    return pd.Series(df.index.date, index=df.index)


def indicators(df, ret_max, vol_n, vol_pct, hold_bars, max_bars):
    close = df["close"]
    open_ = df["open"]

    day = _session_id(df)

    # Apertura de la sesion en curso: el "first" de un groupby por dia
    # siempre corresponde a una barra igual o anterior (cronologicamente) a
    # cualquier otra barra del mismo dia, nunca a una barra futura.
    session_open = open_.groupby(day).transform("first")
    session_ret = close / session_open - 1.0

    # Volatilidad realizada de las ultimas vol_n barras (barras ya cerradas).
    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(window=vol_n, min_periods=vol_n).std()

    # Percentil 80 (vol_pct) historico y EXPANDIDO, calculado unicamente con
    # datos hasta la barra anterior (shift(1)) para no incluir la propia
    # barra actual en su propio umbral.
    vol_threshold = vol.expanding(min_periods=vol_n).quantile(vol_pct).shift(1)

    # Barra que cierra la sesion regular: se detecta por la hora de reloj de
    # la propia barra (dato conocido en el instante de esa barra), nunca
    # comparando con la fecha de la barra siguiente.
    is_last_of_day = pd.Series(df.index.hour == _CLOSE_HOUR, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["session_ret"] = session_ret
    out["vol"] = vol
    out["vol_threshold"] = vol_threshold
    out["is_last_of_day"] = is_last_of_day.astype(float)
    return out


def generate_signals(df, ret_max, vol_n, vol_pct, hold_bars, max_bars):
    ind = indicators(df, ret_max, vol_n, vol_pct, hold_bars, max_bars)

    is_last_of_day = ind["is_last_of_day"] > 0.5
    session_ret = ind["session_ret"]
    vol = ind["vol"]
    vol_threshold = ind["vol_threshold"]

    valid = vol.notna() & vol_threshold.notna() & session_ret.notna()

    entries = (
        is_last_of_day
        & (session_ret < ret_max)
        & (vol < vol_threshold)
        & valid
    ).fillna(False)

    # Como no hay barras durante el hueco nocturno, la barra siguiente a la
    # de entrada ya es la primera barra de la sesion siguiente: desplazar la
    # serie de entradas "hold_bars" posiciones hacia adelante (shift positivo
    # = usa solo datos pasados) coloca la salida exactamente en el cierre de
    # esa barra numero hold_bars de la sesion siguiente.
    hold_exit = entries.shift(hold_bars, fill_value=False)

    # Salida forzosa adicional si la posicion lleva abierta mas de max_bars.
    forced_exit = entries.shift(max_bars, fill_value=False)

    exits = (hold_exit | forced_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits