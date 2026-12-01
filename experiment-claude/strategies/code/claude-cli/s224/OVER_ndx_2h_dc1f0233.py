import pandas as pd
import numpy as np

# Constante de calendario (NO optimizable, NO forma parte de PARAM_SPACE):
# número de barras de 2h que cubre la sesión de contado americana. Se usa
# únicamente para localizar, de forma causal, la última barra de cada sesión
# (posición fija dentro del día, no una hora de reloj ni un parámetro libre).
BARS_PER_SESSION = 4

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "trend_n": (10, 100, "int"),
    "ret_lim": (0.2, 2.0, "float"),
    "range_mult": (0.5, 3.0, "float"),
}


def _session_markers(df):
    """
    Devuelve (is_session_open, is_session_close, position_in_day), todos
    calculados SOLO con información pasada o de la barra actual:

    - is_session_open: True en la primera barra de cada día, detectada
      comparando la fecha de la barra actual con la de la barra ANTERIOR
      (shift(1), pasado). No mira nunca la barra siguiente.
    - position_in_day: posición (0-indexada) de la barra dentro de su día,
      contada con cumcount() a medida que las barras van llegando -> en la
      barra t solo se han contado barras <= t, nunca se necesita saber
      cuántas barras más traerá el día.
    - is_session_close: se cumple en la posición fija BARS_PER_SESSION-1,
      es decir "la barra es el corte" (estructura fija de la sesión), sin
      necesidad de mirar si vendrán más barras ese día.
    """
    date_s = pd.Series(df.index.normalize(), index=df.index)
    is_new_day = (date_s != date_s.shift(1))  # shift(1) = pasado, causal
    day_id = is_new_day.cumsum()
    position_in_day = day_id.groupby(day_id).cumcount()  # causal (cuenta lo ya visto)

    is_session_open = is_new_day
    is_session_close = position_in_day == (BARS_PER_SESSION - 1)

    return is_session_open, is_session_close, position_in_day


def indicators(df, atr_n, trend_n, ret_lim, range_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)  # pasado
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1, skipna=True)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    bar_return = close - open_          # solo datos de la propia barra
    bar_range = high - low              # solo datos de la propia barra

    is_session_open, is_session_close, position_in_day = _session_markers(df)

    ret_over_atr = bar_return / atr.replace(0, np.nan)
    range_over_atr = bar_range / atr.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma_trend": sma_trend,
            "bar_return": bar_return,
            "bar_range": bar_range,
            "ret_over_atr": ret_over_atr,
            "range_over_atr": range_over_atr,
            "position_in_day": position_in_day.astype(float),
            "is_session_open": is_session_open.astype(float),
            "is_session_close": is_session_close.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, trend_n, ret_lim, range_mult):
    ind = indicators(df, atr_n, trend_n, ret_lim, range_mult)

    close = df["close"]
    atr = ind["atr"]
    sma_trend = ind["sma_trend"]
    bar_return = ind["bar_return"]
    bar_range = ind["bar_range"]

    is_session_close = ind["is_session_close"] > 0.5
    is_session_open = ind["is_session_open"] > 0.5

    # (1) cierre no extremo en ninguna dirección
    cond_no_extreme = bar_return.abs() <= (ret_lim * atr)
    # (2) filtro de régimen alcista de fondo
    cond_trend = close > sma_trend
    # (3) rango de la barra de cierre acotado
    cond_range = bar_range < (range_mult * atr)

    entries = is_session_close & cond_no_extreme & cond_trend & cond_range
    entries = entries.fillna(False).astype(bool)

    # Salida incondicional en el cierre de la primera barra de la sesión siguiente
    exits = is_session_open.fillna(False).astype(bool)

    return entries, exits