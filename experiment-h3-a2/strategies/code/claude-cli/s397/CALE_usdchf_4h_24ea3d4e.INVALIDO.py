import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hora_entrada": (0, 23, "int"),
    "max_ret_previo": (-0.01, 0.01, "float"),
    "hold_bars": (2, 20, "int"),
}


def _week_calendar(df):
    """Devuelve, para cada barra: id de semana ISO, día ISO (1=lunes..7=domingo)
    y la posición (entero) de la barra dentro del DataFrame."""
    idx = df.index
    iso = idx.isocalendar()
    weekid = (iso["year"].astype(int) * 100 + iso["week"].astype(int)).values
    isoday = iso["day"].astype(int).values
    pos = np.arange(len(df))
    return weekid, isoday, pos


def _ret_previo_y_exit_pos(df, weekid, isoday, pos):
    close = df["close"]
    idx = df.index

    is_friday = pd.Series(isoday == 5, index=idx)
    pos_ser = pd.Series(pos, index=idx)

    # Cierre del viernes, propagado hacia adelante (solo usa información pasada).
    friday_close_ffill = close.where(is_friday).ffill()

    # Referencia: última barra YA CERRADA (la anterior a la actual).
    last_closed_close = close.shift(1)
    last_friday_close = friday_close_ffill.shift(1)
    ret_previo = last_closed_close / last_friday_close - 1.0

    # Posición de la barra de cierre del viernes de cada semana (o última barra
    # de la semana si no hay viernes, p. ej. festivo).
    friday_pos_per_week = pos_ser.where(is_friday).groupby(weekid).transform("max")
    last_pos_per_week = pos_ser.groupby(weekid).transform("max")
    week_exit_pos = friday_pos_per_week.fillna(last_pos_per_week).astype(int)

    return ret_previo, week_exit_pos


def indicators(df, dia_entrada, hora_entrada, max_ret_previo, hold_bars):
    idx = df.index
    weekid, isoday, pos = _week_calendar(df)
    ret_previo, week_exit_pos = _ret_previo_y_exit_pos(df, weekid, isoday, pos)

    out = pd.DataFrame(index=idx)
    out["dayofweek"] = idx.dayofweek
    out["hour"] = idx.hour
    out["ret_previo"] = ret_previo
    out["week_exit_pos"] = week_exit_pos.values
    out["bar_pos"] = pos
    return out


def generate_signals(df, dia_entrada, hora_entrada, max_ret_previo, hold_bars):
    idx = df.index
    n = len(df)

    weekid, isoday, pos = _week_calendar(df)
    ret_previo, week_exit_pos = _ret_previo_y_exit_pos(df, weekid, isoday, pos)

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    cond_time = (dow == dia_entrada) & (hour == hora_entrada)
    cond_ret = (ret_previo <= max_ret_previo)

    entries = (cond_time & cond_ret).fillna(False).astype(bool)

    exits = pd.Series(False, index=idx)
    entry_positions = np.where(entries.values)[0]
    if len(entry_positions) > 0:
        targets = np.minimum(entry_positions + hold_bars, week_exit_pos.values[entry_positions])
        targets = np.clip(targets, 0, n - 1)
        exits.iloc[targets] = True

    return entries, exits