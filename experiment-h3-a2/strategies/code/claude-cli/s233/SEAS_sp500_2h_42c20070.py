import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (8, 52, "int"),
    "k_panico": (0.5, 4.0, "float"),
}


def _weekly_key(index):
    iso = index.isocalendar()
    return (iso["year"].astype(int) * 100 + iso["week"].astype(int)).astype(int)


def _base_series(df):
    idx = df.index
    week_key = pd.Series(_weekly_key(idx).values, index=idx)

    # Apertura de la semana en curso: transform('first') solo toma la barra
    # mas antigua de cada grupo (nunca una posterior), por lo que es causal.
    week_open = df.groupby(week_key)["open"].transform("first")
    current_week_return = df["close"] / week_open - 1.0

    # Retorno open->close de cada semana YA COMPLETA (se usara mas adelante
    # solo para semanas anteriores a la semana en curso, vease indicators()).
    weekly_open = df.groupby(week_key)["open"].first().sort_index()
    weekly_close = df.groupby(week_key)["close"].last().sort_index()
    weekly_return = weekly_close / weekly_open - 1.0

    dow = pd.Series(idx.dayofweek, index=idx).astype(float)
    hour = pd.Series(idx.hour, index=idx).astype(float)

    # Cambio de dia: compara la fecha actual con la de la barra ANTERIOR
    # (shift(1), hacia atras) -> no usa informacion futura.
    date_part = pd.Series(idx.normalize(), index=idx)
    prev_date = date_part.shift(1)
    is_new_day = (date_part != prev_date).astype(float)
    prev_dow = dow.shift(1)

    # Hora de la ultima barra de la sesion: maximo EXPANDING (causal), solo
    # usa la barra actual y las anteriores, nunca una posterior. Al cabo de
    # pocos dias converge a la hora fija de cierre de sesion.
    running_max_hour = hour.expanding().max()

    return {
        "week_key": week_key,
        "current_week_return": current_week_return,
        "weekly_return": weekly_return,
        "dow": dow,
        "hour": hour,
        "is_new_day": is_new_day,
        "prev_dow": prev_dow,
        "running_max_hour": running_max_hour,
    }


def indicators(df, vol_n, k_panico):
    base = _base_series(df)
    week_key = base["week_key"]
    weekly_return = base["weekly_return"]

    # Desviacion tipica de las `vol_n` semanas YA CERRADAS antes de la semana
    # en curso: rolling sobre la serie semanal + shift(1) para excluir la
    # semana en curso -> nunca usa la semana actual ni semanas posteriores.
    weekly_std_hist = weekly_return.rolling(vol_n, min_periods=vol_n).std()
    weekly_std_prev = weekly_std_hist.shift(1)
    vol_std = week_key.map(weekly_std_prev)

    panic_line = -k_panico * vol_std

    out = pd.DataFrame(index=df.index)
    out["current_week_return"] = base["current_week_return"]
    out["weekly_vol_std"] = vol_std
    out["panic_line"] = panic_line
    out["dayofweek"] = base["dow"]
    out["hour"] = base["hour"]
    out["running_max_hour"] = base["running_max_hour"]
    out["is_new_day"] = base["is_new_day"]
    out["prev_dayofweek"] = base["prev_dow"]
    return out


def generate_signals(df, vol_n, k_panico):
    ind = indicators(df, vol_n, k_panico)

    is_friday = ind["dayofweek"] == 4
    is_last_bar_of_day = ind["hour"] == ind["running_max_hour"]
    is_friday_close = is_friday & is_last_bar_of_day

    not_panic_week = ind["weekly_vol_std"].notna() & (
        ind["current_week_return"] >= ind["panic_line"]
    )

    entries = (is_friday_close & not_panic_week).fillna(False).astype(bool)

    is_new_day = ind["is_new_day"] == 1.0
    prev_was_friday = ind["prev_dayofweek"] == 4
    exits = (is_new_day & prev_was_friday).fillna(False).astype(bool)

    return entries, exits