import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (0, 23, "int"),
    "session_len": (3, 10, "int"),
    "ret_umbral": (0.0005, 0.02, "float"),
    "hold_bars": (4, 40, "int"),
}


def indicators(df, close_hour, session_len, ret_umbral, hold_bars):
    hour = df.index.hour

    # Barra que coincide con el cierre de la sesion de contado japonesa
    is_close_bar = pd.Series(hour == close_hour, index=df.index)

    # Precio de apertura de esa misma sesion: session_len-1 barras atras
    # (shift positivo -> solo usa informacion pasada, sin fuga de futuro)
    session_open_price = df["open"].shift(session_len - 1)

    # Retorno de la sesion japonesa ya cerrada, materializado en la barra
    # de cierre de dicha sesion
    ret_sesion = df["close"] / session_open_price - 1

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["is_close_bar"] = is_close_bar
    out["session_open_price"] = session_open_price
    out["ret_sesion"] = ret_sesion
    out["ret_umbral_neg"] = -ret_umbral
    return out


def generate_signals(df, close_hour, session_len, ret_umbral, hold_bars):
    ind = indicators(df, close_hour, session_len, ret_umbral, hold_bars)

    is_close_bar = ind["is_close_bar"]
    ret_sesion = ind["ret_sesion"]

    entries = is_close_bar & (ret_sesion < -ret_umbral)
    entries = entries.fillna(False).astype(bool)

    # Salida puramente de calendario: hold_bars barras despues de la entrada
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits