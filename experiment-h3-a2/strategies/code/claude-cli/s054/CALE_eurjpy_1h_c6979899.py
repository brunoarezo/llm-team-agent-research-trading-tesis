import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "drop_thr": (-0.02, 0.02, "float"),
    "hold_bars": (5, 100, "int"),
    "atr_period": (10, 30, "int"),
    "atr_mult": (0.5, 4.0, "float"),
}


def _prev_friday_session_return(df, entry_hour):
    """
    Retorno de la sesion del viernes, desde entry_hour hasta el cierre del viernes,
    calculado SOLO con datos del propio dia (viernes) y luego desplazado hacia
    adelante en la secuencia de dias de trading, de forma que el valor solo
    queda disponible a partir del dia de trading SIGUIENTE al viernes (tipicamente
    el lunes). Ningun bar del propio viernes -ni de dias anteriores- ve jamas
    su propio cierre futuro.
    """
    idx = df.index
    day_key = idx.normalize()

    per_day_ret = {}
    for day, g in df.groupby(day_key):
        if day.dayofweek == 4:  # viernes
            sub = g[g.index.hour == entry_hour]
            if len(sub) > 0:
                entry_price = sub["close"].iloc[0]
                day_close = g["close"].iloc[-1]
                if entry_price != 0 and not np.isnan(entry_price):
                    per_day_ret[day] = (day_close / entry_price) - 1.0

    unique_days = pd.DatetimeIndex(sorted(pd.unique(day_key))).sort_values()
    ret_by_day = pd.Series(np.nan, index=unique_days, dtype=float)
    for d, v in per_day_ret.items():
        ret_by_day.loc[d] = v

    # Desplaza una posicion en la secuencia REAL de dias de trading (no en
    # dias calendario): el valor calculado con datos del viernes solo se
    # "publica" a partir del dia de trading siguiente (lunes), nunca en el
    # propio viernes.
    attached = ret_by_day.shift(1).ffill()

    return pd.Series(day_key, index=idx).map(attached)


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, entry_hour, drop_thr, hold_bars, atr_period, atr_mult):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    prev_friday_ret = _prev_friday_session_return(df, entry_hour)
    atr = _atr(df, atr_period)

    is_monday_entry_hour = ((dow == 0) & (hour == entry_hour)).astype(float)

    out = pd.DataFrame(
        {
            "prev_friday_session_ret": prev_friday_ret,
            "atr": atr,
            "is_monday_entry_hour": is_monday_entry_hour,
            "dow": dow.astype(float),
            "hour": hour.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour, drop_thr, hold_bars, atr_period, atr_mult):
    ind = indicators(df, entry_hour, drop_thr, hold_bars, atr_period, atr_mult)

    raw_entry = (
        (ind["is_monday_entry_hour"] > 0.5)
        & ind["prev_friday_session_ret"].notna()
        & (ind["prev_friday_session_ret"] < drop_thr)
    ).values

    close = df["close"].values
    atr_arr = ind["atr"].values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    atr_at_entry = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            adverse_move = entry_price - close[i]
            stop_triggered = (
                not np.isnan(atr_at_entry)
                and atr_at_entry > 0
                and adverse_move >= atr_mult * atr_at_entry
            )
            time_exit = bars_since_entry >= hold_bars

            if stop_triggered or time_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                atr_at_entry = np.nan
                bars_since_entry = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                atr_at_entry = atr_arr[i]
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits