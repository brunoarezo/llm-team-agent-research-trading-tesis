import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "us_open_hour": (8, 20, "int"),
    "hold_bars": (1, 8, "int"),
    "pre_len": (2, 20, "int"),
    "pre_ret_max": (0.0, 0.03, "float"),
    "act_min": (0.0, 2.0, "float"),
}


def indicators(df, us_open_hour, hold_bars, pre_len, pre_ret_max, act_min):
    close = df["close"]
    volume = df["volume"]

    hour = pd.Series(df.index.hour, index=df.index)

    # Marca de apertura de sesión US sobre la grilla de 2h (sin usar info futura:
    # depende solo de la hora de la propia barra).
    is_us_open_bar = (hour == (us_open_hour % 24)).astype(float)

    # Retorno del tramo previo (asiático/europeo), medido con barras ya cerradas
    # antes de la barra actual: close.shift(1) vs close.shift(1+pre_len).
    pre_ret = close.shift(1) / close.shift(1 + pre_len) - 1.0

    # Actividad de la barra previa relativa a su media móvil de 50 barras
    # (ambas calculadas con información ya conocida al cierre de esa barra previa).
    vol_prev = volume.shift(1)
    vol_ma50 = volume.shift(1).rolling(window=50, min_periods=50).mean()
    act_ratio = vol_prev / vol_ma50

    out = pd.DataFrame(
        {
            "hour": hour,
            "is_us_open_bar": is_us_open_bar,
            "pre_ret": pre_ret,
            "vol_prev": vol_prev,
            "vol_ma50": vol_ma50,
            "act_ratio": act_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, us_open_hour, hold_bars, pre_len, pre_ret_max, act_min):
    ind = indicators(
        df,
        us_open_hour=us_open_hour,
        hold_bars=hold_bars,
        pre_len=pre_len,
        pre_ret_max=pre_ret_max,
        act_min=act_min,
    )

    is_us_open_bar = ind["is_us_open_bar"] == 1.0
    pre_ret_ok = ind["pre_ret"] <= pre_ret_max
    act_ok = ind["act_ratio"] > act_min

    valid = ind["pre_ret"].notna() & ind["act_ratio"].notna()

    entries = is_us_open_bar & pre_ret_ok & act_ok & valid
    entries = entries.fillna(False)

    # Salida por tiempo: hold_bars barras después de cada entrada. shift(hold_bars)
    # mira hacia atrás en el tiempo (una entrada pasada), nunca hacia adelante.
    exits = entries.shift(hold_bars).fillna(False)
    exits = exits.astype(bool)

    entries = entries.astype(bool)

    return entries, exits