import pandas as pd
import numpy as np

PARAM_SPACE = {
    "crash_thr": (0.01, 0.15, "float"),   # umbral de caida semanal que bloquea la entrada
    "stop_atr": (1.0, 5.0, "float"),      # stop de perdida no realizada en multiplos de ATR
    "atr_n": (5, 30, "int"),              # numero de barras para el ATR
}


def _last_bar_of_day_flag(df):
    """
    Marca la ultima barra de 4h de cada dia usando UNICAMENTE la hora de la
    propia barra y un maximo expansivo (solo pasado + presente, nunca futuro).
    No depende de filas posteriores, por lo que no puede filtrar informacion
    futura aunque los datos futuros cambien.
    """
    hour = pd.Series(df.index.hour, index=df.index, dtype=float)
    running_max_hour = hour.expanding(min_periods=1).max()
    is_last_of_day = (hour == running_max_hour)
    return hour, running_max_hour, is_last_of_day


def _weekly_return_causal(df, is_last_of_day):
    """
    Retorno de la ultima semana COMPLETA (cierre del viernes anterior vs el
    cierre del viernes precedente), construido solo con ffill hacia adelante
    (nunca bfill) y con un shift(1) POSITIVO aplicado sobre la subserie de
    viernes (mueve el valor del viernes anterior hacia el viernes actual,
    algo estrictamente pasado, no futuro).
    """
    close = df["close"]
    dayofweek = pd.Series(df.index.dayofweek, index=df.index)
    is_friday_close = is_last_of_day & (dayofweek == 4)

    friday_close = close.where(is_friday_close)
    # valor vigente = cierre del ULTIMO viernes ya cerrado (solo pasado)
    last_friday_close = friday_close.ffill()

    friday_only = friday_close.dropna()
    # en la posicion del viernes t, coloca el cierre del viernes t-1 (pasado)
    prev_friday_only = pd.Series(friday_only.shift(1).values, index=friday_only.index)
    prev_friday_close = prev_friday_only.reindex(df.index).ffill()

    weekly_return = last_friday_close / prev_friday_close - 1.0
    return weekly_return, last_friday_close, prev_friday_close


def _atr_causal(df, atr_n):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)  # pasado, causal

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, crash_thr, stop_atr, atr_n):
    hour, running_max_hour, is_last_of_day = _last_bar_of_day_flag(df)
    weekly_return, last_friday_close, prev_friday_close = _weekly_return_causal(df, is_last_of_day)
    atr = _atr_causal(df, atr_n)

    dayofweek = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["running_max_hour"] = running_max_hour
    out["is_last_of_day"] = is_last_of_day.astype(float)
    out["dayofweek"] = dayofweek.astype(float)
    out["last_friday_close"] = last_friday_close
    out["prev_friday_close"] = prev_friday_close
    out["weekly_return"] = weekly_return
    out["crash_margin"] = weekly_return + crash_thr  # >=0 => pasa el filtro
    out["atr"] = atr
    out["stop_distance"] = stop_atr * atr

    return out


def generate_signals(df, crash_thr, stop_atr, atr_n):
    ind = indicators(df, crash_thr, stop_atr, atr_n)

    is_last_of_day = ind["is_last_of_day"].fillna(0).astype(bool).to_numpy()
    dayofweek = ind["dayofweek"].to_numpy()
    weekly_return = ind["weekly_return"].to_numpy()
    atr = ind["atr"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # condicion de entrada: ultima barra del lunes + filtro de caida semanal
    monday_close = is_last_of_day & (dayofweek == 0)
    wednesday_close = is_last_of_day & (dayofweek == 2)

    crash_ok = weekly_return >= -crash_thr
    # NaN (arranque de la serie, sin dos viernes completos aun) => no entra
    crash_ok = np.where(np.isnan(weekly_return), False, crash_ok)

    entry_condition = monday_close & crash_ok

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if entry_condition[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
        else:
            stop_hit = False
            if not np.isnan(entry_atr):
                unrealized = close[i] - entry_price
                if unrealized <= -stop_atr * entry_atr:
                    stop_hit = True

            if wednesday_close[i] or stop_hit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits