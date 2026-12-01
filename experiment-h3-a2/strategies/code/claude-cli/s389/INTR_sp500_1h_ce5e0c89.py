import pandas as pd
import numpy as np

PARAM_SPACE = {
    "r_min": (0.0, 0.06, "float"),      # retorno semanal negativo minimo exigido (en valor absoluto)
    "ma_len": (5, 60, "int"),           # longitud de la media movil de referencia
    "entry_hour": (0, 23, "int"),       # hora (del timestamp de la barra) que se considera "pre-cierre" del viernes
    "h": (1, 3, "int"),                 # numero de barra de la sesion del lunes en la que se sale
}


def _week_cum_return(df):
    """Retorno acumulado desde el cierre de la semana anterior (causal: solo usa
    cierres de barras ya cerradas, nunca datos futuros)."""
    iso = df.index.isocalendar()
    week_key = iso["year"].astype(str) + "-" + iso["week"].astype(str)

    prev_close = df["close"].shift(1)
    # Valor del "prev_close" en la primera barra de cada semana == cierre de la
    # semana anterior. Es un valor ya conocido (pasado) para cualquier barra
    # posterior de esa misma semana, por lo tanto es causal.
    ref_close = prev_close.groupby(week_key).transform("first")

    week_ret = df["close"] / ref_close - 1.0
    return week_ret, week_key


def indicators(df, r_min, ma_len, entry_hour, h):
    week_ret, week_key = _week_cum_return(df)
    ma = df["close"].rolling(window=ma_len, min_periods=ma_len).mean()

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    day_key = pd.Series(df.index.date, index=df.index)
    bar_in_day = day_key.groupby(day_key).cumcount() if False else df.groupby(day_key).cumcount()

    out = pd.DataFrame(index=df.index)
    out["week_ret"] = week_ret
    out["ma"] = ma
    out["close_minus_ma"] = df["close"] - ma
    out["weekday"] = weekday
    out["hour"] = hour
    out["bar_in_day"] = bar_in_day
    out["is_friday_entry_hour"] = (weekday == 4) & (hour == entry_hour)
    out["is_monday"] = (weekday == 0)
    return out


def generate_signals(df, r_min, ma_len, entry_hour, h):
    ind = indicators(df, r_min, ma_len, entry_hour, h)

    weak_week = ind["week_ret"] < -abs(r_min)
    below_ma = df["close"] < ind["ma"]
    is_entry_bar = ind["is_friday_entry_hour"]

    entries = (is_entry_bar & weak_week & below_ma).fillna(False)

    is_exit_bar = ind["is_monday"] & (ind["bar_in_day"] == (h - 1))
    exits = is_exit_bar.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits