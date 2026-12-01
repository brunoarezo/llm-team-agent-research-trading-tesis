import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (12, 15, "int"),
    "ma_n": (10, 60, "int"),
    "prev_n": (3, 20, "int"),
    "week_lookback": (2, 10, "int"),
}


def _week_id(df):
    iso = df.index.isocalendar()
    return iso["year"].astype(str) + "-" + iso["week"].astype(str)


def indicators(df, entry_hour, ma_n, prev_n, week_lookback):
    close = df["close"]
    hour = df.index.hour
    wk = _week_id(df)

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    # Retorno acumulado de la semana hasta la barra actual, usando barras
    # ya cerradas: comparamos el close actual contra el close de la
    # apertura semanal (primera barra observada de esa semana), sin usar
    # ninguna barra futura. week_lookback acota cuántas barras atrás de la
    # semana se usan como referencia de "inicio de semana" (evita mirar
    # una sola barra ruidosa como ancla).
    week_open_ref = (
        close.groupby(wk)
        .transform(lambda s: s.rolling(week_lookback, min_periods=1).mean().shift(1))
    )
    week_ret = (close - week_open_ref) / week_open_ref

    # Máximo de las prev_n barras previas a cada barra (excluye la actual).
    prev_max = close.shift(1).rolling(prev_n, min_periods=prev_n).max()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["week_ret"] = week_ret
    out["prev_max"] = prev_max
    out["hour"] = hour
    out["is_friday"] = df.index.dayofweek == 4
    out["is_entry_hour"] = hour == entry_hour
    return out


def generate_signals(df, entry_hour, ma_n, prev_n, week_lookback):
    close = df["close"]
    ind = indicators(df, entry_hour, ma_n, prev_n, week_lookback)

    is_friday = ind["is_friday"]
    dates = df.index.normalize()

    # Entrada: viernes, en la barra de entry_hour, semana débil hasta ahí
    # y precio por debajo de su media móvil.
    weak_week = ind["week_ret"] < 0
    below_ma = close < ind["ma"]
    entries = is_friday & ind["is_entry_hour"] & weak_week & below_ma
    entries = entries.fillna(False)

    # Salida: última barra de la sesión del viernes (última barra de cada
    # día que sea viernes), o antes si el close supera el máximo de las
    # prev_n barras previas a la entrada actual (mientras seguimos dentro
    # de esa sesión de viernes).
    last_bar_of_day = is_friday & (dates != dates.to_series().shift(-1).values) & is_friday
    # última barra observada de cada día (comparando con el día de la
    # barra siguiente, sin usar valores futuros de precio, solo de índice)
    next_date = pd.Series(dates, index=df.index).shift(-1)
    is_last_bar_friday = is_friday & (next_date.values != dates.values)

    breakout_exit = is_friday & (close > ind["prev_max"])
    breakout_exit = breakout_exit.fillna(False)

    exits = (is_last_bar_friday | breakout_exit).fillna(False)

    return entries, exits