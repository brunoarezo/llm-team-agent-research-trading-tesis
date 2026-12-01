import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (17, 22, "int"),        # hora UTC del tramo previo al cierre de NY (varía con horario de verano/invierno de NY)
    "dias_mask": (1, 31, "int"),            # bitmask lun(bit0)..vie(bit4): que días de la semana se opera
    "hold_bars": (1, 8, "int"),             # barras horarias que se mantiene la posición
    "retorno_umbral": (-0.008, -0.0001, "float"),  # el retorno de sesión debe ser más negativo que esto para disparar
}


def _session_return(df):
    idx = df.index
    day = pd.Series(idx.date, index=idx)

    # close de la primera barra de cada día (00:00 UTC), sin usar información futura:
    # transform('first') toma el primer registro cronológico del grupo, que siempre
    # ocurre en o antes de la barra actual.
    day_first_close = df["close"].groupby(day).transform("first")

    prev_close = df["close"].shift(1)
    prev_day = day.shift(1)

    session_return = prev_close / day_first_close - 1.0
    # solo válido si la barra anterior pertenece al mismo día (evita mezclar con el día previo)
    session_return = session_return.where(prev_day.values == day.values)

    return session_return, day_first_close


def indicators(df, hora_entrada, dias_mask, hold_bars, retorno_umbral):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)  # lunes=0 ... domingo=6

    session_return, day_first_close = _session_return(df)

    bit_for_dow = dow.map(lambda d: (1 << d) if d < 5 else 0)
    dia_activo = ((bit_for_dow.astype(int) & int(dias_mask)) > 0) & (dow < 5)

    hora_valida = hour == hora_entrada

    out = pd.DataFrame(index=idx)
    out["session_return"] = session_return
    out["day_first_close"] = day_first_close
    out["hour"] = hour
    out["dayofweek"] = dow
    out["dia_activo"] = dia_activo.astype(float)
    out["hora_valida"] = hora_valida.astype(float)
    out["retorno_umbral"] = float(retorno_umbral)

    return out


def generate_signals(df, hora_entrada, dias_mask, hold_bars, retorno_umbral):
    ind = indicators(df, hora_entrada, dias_mask, hold_bars, retorno_umbral)

    entries = (
        (ind["hora_valida"] > 0)
        & (ind["dia_activo"] > 0)
        & (ind["session_return"] < retorno_umbral)
    )
    entries = entries.fillna(False)

    exits = entries.shift(hold_bars).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits