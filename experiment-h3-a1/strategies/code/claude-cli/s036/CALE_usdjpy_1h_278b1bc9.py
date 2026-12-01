import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dow_mode": (0, 2, "int"),          # 0: {lun,mar} 1: {lun,mar,mié} 2: {mar,mié}
    "entry_lead_h": (1, 5, "int"),      # horas antes del fixing (00:55 UTC) para abrir -> hora entrada = (24 - entry_lead_h) % 24
    "exit_h": (2, 6, "int"),            # hora UTC de salida (tras Tokio, antes de Londres)
    "ret_n": (2, 12, "int"),            # nº de barras 1h cerradas usadas para el filtro de momentum
    "ret_threshold": (-1.0, 2.0, "float"),  # umbral de retorno acumulado (en %) para no comprar sobre impulso
}

_FIXING_HOUR_UTC = 0  # el fixing de las 09:55 JST cae ~00:55 UTC -> lo referenciamos a la barra que abre en 00:00 UTC

_DOW_SETS = {
    0: {0, 1},       # lunes, martes
    1: {0, 1, 2},    # lunes, martes, miércoles
    2: {1, 2},       # martes, miércoles
}


def _entry_hour(entry_lead_h):
    return (_FIXING_HOUR_UTC - entry_lead_h) % 24


def indicators(df, dow_mode, entry_lead_h, exit_h, ret_n, ret_threshold):
    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    logret = np.log(df["close"] / df["close"].shift(1))
    # suma de retornos de las últimas ret_n barras YA CERRADAS al momento de abrir la barra actual:
    # rolling(ret_n) evaluado en t-1 y desplazado una barra para que en t solo veamos barras < t.
    roll_sum = logret.rolling(window=ret_n, min_periods=ret_n).sum()
    ret_cum_pct = roll_sum.shift(1) * 100.0

    entry_hour_val = _entry_hour(entry_lead_h)
    dow_set = _DOW_SETS[int(dow_mode)]
    dow_ok = dow.isin(dow_set).astype(int)

    fallback_hold = (exit_h - entry_hour_val) % 24
    if fallback_hold == 0:
        fallback_hold = 1

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["dow"] = dow
    out["ret_cum_pct"] = ret_cum_pct
    out["dow_ok"] = dow_ok
    out["entry_hour"] = entry_hour_val
    out["exit_hour"] = exit_h
    out["fallback_hold_bars"] = fallback_hold
    return out


def generate_signals(df, dow_mode, entry_lead_h, exit_h, ret_n, ret_threshold):
    ind = indicators(df, dow_mode, entry_lead_h, exit_h, ret_n, ret_threshold)

    entry_hour_val = int(ind["entry_hour"].iloc[0])
    fallback_hold = int(ind["fallback_hold_bars"].iloc[0])

    entries = (
        (ind["hour"] == entry_hour_val)
        & (ind["dow_ok"] == 1)
        & (ind["ret_cum_pct"] < ret_threshold)
    )
    entries = entries.fillna(False)

    exit_hour_match = (ind["hour"] == exit_h)

    entry_flag = entries.astype(int)
    group_id = entry_flag.cumsum()
    pos_in_group = (
        pd.Series(np.arange(len(df)), index=df.index)
        .groupby(group_id)
        .transform(lambda s: s - s.iloc[0])
    )

    exits_fallback = (group_id > 0) & (pos_in_group == fallback_hold) & (~exit_hour_match)

    exits = exit_hour_match | exits_fallback
    exits = exits.fillna(False)

    return entries, exits