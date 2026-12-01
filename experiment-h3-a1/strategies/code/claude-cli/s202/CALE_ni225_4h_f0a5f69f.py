import pandas as pd
import numpy as np

PARAM_SPACE = {
    "session_bars": (4, 8, "int"),
    "ma_period": (60, 200, "int"),
    "lower_frac": (0.15, 0.5, "float"),
    "neg_ret_thresh": (-0.02, 0.0, "float"),
    "hold_sessions": (1, 4, "int"),
}


def indicators(df, session_bars, ma_period, lower_frac, neg_ret_thresh, hold_sessions):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Día calendario de cada barra: la clave de agrupación es el propio
    # timestamp de la barra (información disponible en el momento, no futura).
    day = df.index.date

    # Posición (0-indexada) de la barra dentro de su sesión/día. cumcount()
    # solo cuenta barras YA vistas de ese mismo día: es causal por construcción,
    # nunca necesita saber cuántas barras tendrá el día en total.
    bar_in_day = close.groupby(day).cumcount()
    is_last_bar = (bar_in_day == (session_bars - 1))

    # Rango de la sesión acumulado únicamente con barras ya cerradas de ese
    # mismo día (cummax/cummin dentro de cada grupo: solo pasado y presente).
    session_high = high.groupby(day).cummax()
    session_low = low.groupby(day).cummin()
    session_range = (session_high - session_low).replace(0, np.nan)
    range_position = (close - session_low) / session_range

    # Cierre de la última sesión completada: se fija el close solo en las
    # barras marcadas como cierre de sesión (is_last_bar), se propaga hacia
    # adelante con ffill (usa solo valores pasados) y se retrasa una barra
    # con shift(1) (shift positivo = solo pasado) para excluir el cierre de
    # la sesión actual del propio dato "previo".
    completed_close = close.where(is_last_bar)
    completed_close_ffill = completed_close.ffill()
    prev_session_close = completed_close_ffill.shift(1)

    session_return = close / prev_session_close - 1.0

    ma = close.rolling(ma_period, min_periods=ma_period).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_in_day"] = bar_in_day.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["session_high"] = session_high
    out["session_low"] = session_low
    out["range_position"] = range_position
    out["prev_session_close"] = prev_session_close
    out["session_return"] = session_return
    out["ma"] = ma
    return out


def generate_signals(df, session_bars, ma_period, lower_frac, neg_ret_thresh, hold_sessions):
    ind = indicators(df, session_bars, ma_period, lower_frac, neg_ret_thresh, hold_sessions)

    is_last_bar = ind["is_last_bar"] > 0.5
    negative_session = ind["session_return"] <= neg_ret_thresh          # (1) retorno de sesión ya materializado y negativo
    weak_close = ind["range_position"] <= lower_frac                     # (2) cierre en el tramo bajo del rango de la sesión
    above_trend = df["close"] > ind["ma"]                                 # (3) filtro de tendencia estructural

    entries = (is_last_bar & negative_session & weak_close & above_trend).fillna(False)

    # Salida al cierre de la sesión N sesiones después (N = hold_sessions),
    # asumiendo ~session_bars barras de 4h por sesión. shift(+n) solo mira
    # hacia atrás: la salida de hoy "recuerda" una entrada de hace n barras.
    hold_bars = int(session_bars * hold_sessions)
    exits = entries.shift(hold_bars, fill_value=False)

    return entries, exits