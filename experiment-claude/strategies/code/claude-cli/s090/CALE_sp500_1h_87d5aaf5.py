import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ret_umbral": (-0.02, 0.02, "float"),
    "hold_bars": (2, 12, "int"),
    "hora_entrada": (6, 12, "int"),
    "hora_cierre": (15, 23, "int"),
}


def _week_context(df):
    """Devuelve (week_ret_mon_thu, dow, hour) alineados con df.

    week_ret_mon_thu se calcula únicamente con barras de lunes a jueves
    (open del primer bar lunes-jueves de la semana vs close del último bar
    lunes-jueves de la semana). Para las barras del viernes ese valor ya
    está completamente determinado por barras previas (no hay solapamiento
    con el propio viernes), así que no hay uso de información futura al
    consumirlo en el viernes.
    """
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    iso = idx.isocalendar()
    week_id = (iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64))
    week_id.index = idx

    mon_thu = dow <= 3
    week_open = df.loc[mon_thu, "open"].groupby(week_id[mon_thu]).first()
    week_close = df.loc[mon_thu, "close"].groupby(week_id[mon_thu]).last()
    week_ret = (week_close / week_open) - 1.0

    week_ret_full = week_id.map(week_ret)
    return week_ret_full, dow, hour


def indicators(df, ret_umbral, hold_bars, hora_entrada, hora_cierre):
    week_ret, dow, hour = _week_context(df)
    is_friday = dow == 4
    threshold_effective = max(0.0, ret_umbral)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    # Solo se muestra en viernes: es el único día en que la señal lo usa.
    out["week_ret_mon_thu"] = week_ret.where(is_friday)
    out["threshold_effective"] = threshold_effective
    out["hold_bars"] = hold_bars
    out["hora_entrada"] = hora_entrada
    out["hora_cierre"] = hora_cierre
    return out


def generate_signals(df, ret_umbral, hold_bars, hora_entrada, hora_cierre):
    week_ret, dow, hour = _week_context(df)

    is_friday = dow == 4
    valid_week_ret = week_ret.notna()
    threshold_effective = max(0.0, ret_umbral)

    # Entrada: viernes, a la hora de sesión europea, si la semana (lun-jue,
    # todas barras ya cerradas) fue negativa o quedó por debajo del umbral.
    entries = (
        is_friday
        & (hour == hora_entrada)
        & valid_week_ret
        & (week_ret < threshold_effective)
    )
    entries = entries.fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras después de la entrada (shift
    # positivo = solo usa información pasada, ninguna barra futura).
    time_exit = entries.shift(hold_bars).fillna(False).astype(bool)

    # Salida forzada: no superar el cierre de la sesión del viernes.
    forced_close_exit = is_friday & (hour >= hora_cierre)

    exits = (time_exit | forced_close_exit).fillna(False).astype(bool)

    return entries, exits