import numpy as np
import pandas as pd

PARAM_SPACE = {
    "gap_k": (0.5, 3.0, "float"),
    "gap_lookback": (10, 120, "int"),
    "trend_n": (10, 100, "int"),
    "session_open_hour": (6, 10, "int"),
    "session_close_hour": (13, 18, "int"),
}


def _session_masks(df, session_open_hour, session_close_hour):
    hours = df.index.hour
    is_open_bar = hours == session_open_hour
    is_close_bar = hours == session_close_hour
    return is_open_bar, is_close_bar


def indicators(df, gap_k, gap_lookback, trend_n, session_open_hour, session_close_hour):
    close = df["close"]

    is_open_bar, is_close_bar = _session_masks(df, session_open_hour, session_close_hour)

    # Última barra de sesión (barra de cierre) por cada día previo.
    # last_session_close: el close de la última barra de "close bar" vista hasta el momento,
    # propagada hacia adelante (solo usa información pasada).
    last_session_close = close.where(is_close_bar).ffill()
    # Valor de esa referencia tal como estaba ANTES de la barra actual (para no
    # usar el propio close de la barra de apertura si coincidiera).
    last_session_close_prev = last_session_close.shift(1)

    # Rendimiento nocturno: log(close de la barra de apertura / close de la
    # última barra de sesión anterior). Solo tiene sentido en barras de apertura,
    # pero se calcula para toda la serie usando datos ya conocidos.
    overnight_ret = np.log(close / last_session_close_prev)

    # Desviación del rendimiento nocturno, medida solo sobre las barras de
    # apertura pasadas (para no diluir con horas irrelevantes). Se calcula
    # sobre la serie completa de overnight_ret pero solo tiene valores
    # "útiles" en las barras de apertura; usamos rolling causal.
    overnight_ret_at_open = overnight_ret.where(is_open_bar)
    # Rellenamos hacia adelante entre barras de apertura para poder hacer un
    # rolling estándar causal sin mirar al futuro; luego se evalúa solo en
    # barras de apertura.
    gap_std = overnight_ret_at_open.rolling(gap_lookback, min_periods=max(5, gap_lookback // 3)).std()
    gap_std = gap_std.ffill().shift(1)  # desviación conocida ANTES de la barra actual

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["overnight_ret"] = overnight_ret
    out["gap_std"] = gap_std
    out["trend_ma"] = trend_ma
    out["is_open_bar"] = is_open_bar
    out["is_close_bar"] = is_close_bar
    out["last_session_close_prev"] = last_session_close_prev
    return out


def generate_signals(df, gap_k, gap_lookback, trend_n, session_open_hour, session_close_hour):
    close = df["close"]
    ind = indicators(df, gap_k, gap_lookback, trend_n, session_open_hour, session_close_hour)

    is_open_bar = ind["is_open_bar"]
    is_close_bar = ind["is_close_bar"]
    overnight_ret = ind["overnight_ret"]
    gap_std = ind["gap_std"]
    trend_ma = ind["trend_ma"]
    last_session_close_prev = ind["last_session_close_prev"]

    threshold = -gap_k * gap_std

    gap_down_abnormal = overnight_ret <= threshold
    regime_ok = close > trend_ma

    entries = is_open_bar & gap_down_abnormal & regime_ok & gap_std.notna() & trend_ma.notna()

    # Salida: en la barra de cierre de sesión, o antes si el precio recupera
    # el nivel de cierre previo a la franja nocturna (hueco cerrado).
    gap_recovered = close >= last_session_close_prev
    # Solo evaluamos "hueco cerrado" en barras posteriores a la apertura del
    # mismo día; para simplificar y evitar mirar al futuro, se marca como
    # posible salida cualquier barra donde se cumpla la condición de
    # recuperación, y el motor de backtest cerrará en la primera que ocurra
    # tras la entrada (comportamiento estándar de exits booleanos).
    exits = (is_close_bar | gap_recovered) & (~is_open_bar | False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits