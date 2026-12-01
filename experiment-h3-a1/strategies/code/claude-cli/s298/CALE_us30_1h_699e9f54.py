import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (10, 20, "int"),
    "exit_hour": (12, 23, "int"),
    "week_thr": (0.001, 0.03, "float"),
    "tp_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _weekly_return(df):
    idx = df.index
    iso = idx.isocalendar()
    week_id = (iso["year"].astype(int) * 100 + iso["week"].astype(int))
    week_id = pd.Series(week_id.values, index=idx)

    prev_close = df["close"].shift(1)

    # primer bar de cada semana ISO: solo mira hacia atrás (week_id.shift(1))
    is_first_of_week = week_id.ne(week_id.shift(1))
    is_first_of_week.iloc[0] = True

    # referencia = cierre de la barra anterior al primer bar de la semana
    # (es decir, el cierre de la última barra de la semana previa)
    week_ref_raw = prev_close.where(is_first_of_week)
    week_ref = week_ref_raw.groupby(week_id).ffill()

    weekly_ret = prev_close / week_ref - 1.0
    return weekly_ret, week_id


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, entry_hour, exit_hour, week_thr, tp_atr, atr_n):
    weekly_ret, week_id = _weekly_return(df)
    atr = _atr(df, atr_n)

    out = pd.DataFrame(index=df.index)
    out["weekly_return"] = weekly_ret
    out["atr"] = atr
    out["week_id"] = week_id
    return out


def generate_signals(df, entry_hour, exit_hour, week_thr, tp_atr, atr_n):
    idx = df.index
    hour = idx.hour
    dow = idx.dayofweek  # 4 = viernes

    weekly_ret, _week_id = _weekly_return(df)
    atr = _atr(df, atr_n)

    is_friday = pd.Series(dow == 4, index=idx)
    at_entry_hour = pd.Series(hour == entry_hour, index=idx)
    at_exit_hour = pd.Series(hour == exit_hour, index=idx)

    # semana bajista medida SOLO con cierres ya ocurridos hasta la barra previa
    bearish_week = weekly_ret < -week_thr

    entries = (is_friday & at_entry_hour & bearish_week).fillna(False)

    # agrupamos por día calendario (normalize) para propagar hacia adelante
    # (ffill = solo pasado/presente) el precio y el ATR de entrada dentro
    # de la misma sesión de viernes, sin usar ningún dato futuro
    day_id = pd.Series(idx.normalize(), index=idx)

    entry_close = df["close"].where(entries)
    entry_atr = atr.where(entries)

    entry_close_ff = entry_close.groupby(day_id).ffill()
    entry_atr_ff = entry_atr.groupby(day_id).ffill()

    has_open_position = entry_close_ff.notna() & is_friday

    tp_hit = has_open_position & (
        (df["close"] - entry_close_ff) >= (tp_atr * entry_atr_ff)
    )

    time_exit = is_friday & at_exit_hour & has_open_position

    exits = (tp_hit | time_exit).fillna(False)
    exits = exits & ~entries

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits