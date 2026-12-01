import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (13, 17, "int"),
    "hora_apertura": (7, 11, "int"),
    "hold_bars": (0, 5, "int"),
    "ret_min": (-0.08, 0.02, "float"),
}


def indicators(df, hora_cierre, hora_apertura, hold_bars, ret_min):
    hour = df.index.hour

    is_open_bar = pd.Series(hour == hora_apertura, index=df.index)
    is_close_bar = pd.Series(hour == hora_cierre, index=df.index)

    # Precio de apertura de la sesión diurna, propagado hacia adelante
    # dentro del mismo día (solo usa información pasada del mismo día).
    day_open_raw = df["open"].where(is_open_bar)
    day_open = day_open_raw.groupby(df.index.date).ffill()

    # Retorno acumulado de la sesión diurna hasta la barra actual.
    session_ret = df["close"] / day_open - 1.0

    out = pd.DataFrame(
        {
            "day_open": day_open,
            "session_ret": session_ret,
            "is_open_bar": is_open_bar.astype(float),
            "is_close_bar": is_close_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, hora_apertura, hold_bars, ret_min):
    ind = indicators(df, hora_cierre, hora_apertura, hold_bars, ret_min)

    is_close_bar = ind["is_close_bar"] > 0
    is_open_bar = ind["is_open_bar"] > 0
    session_ret = ind["session_ret"]

    # Entrada: al cierre de la sesión japonesa, salvo que la sesión diurna
    # ya haya caído más de ret_min (evita comprar tras un desplome en curso).
    entries = is_close_bar & session_ret.notna() & (session_ret > ret_min)
    entries = entries.fillna(False)

    # Salida: hold_bars barras después de la barra de reapertura
    # (desplazamiento hacia adelante en el tiempo, no lookahead).
    exits = is_open_bar.shift(hold_bars, fill_value=False)
    exits = exits.fillna(False)

    return entries.astype(bool), exits.astype(bool)