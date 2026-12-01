import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (17, 23, "int"),
    "hora_apertura": (9, 17, "int"),
    "hora_salida": (0, 6, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
}


def indicators(df, hora_entrada, hora_apertura, hora_salida, k_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # True Range y ATR causales (solo datos ya cerrados)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    hour = df.index.hour

    # Precio de cierre de la barra que marca la apertura de la sesión
    # americana en curso, propagado hacia adelante (nunca hacia atrás)
    # hasta la siguiente barra de apertura.
    mask_apertura = hour == hora_apertura
    session_open_close = close.where(mask_apertura).ffill()

    # Movimiento de la sesión americana en curso, en unidades de precio,
    # medido en cada barra (solo es relevante en la barra de hora_entrada,
    # pero se expone continuo para poder auditar el cálculo).
    session_move = close - session_open_close

    # Ratio del movimiento frente al ATR: valores positivos altos indican
    # una subida ya realizada que se quiere evitar perseguir.
    session_move_atr_ratio = session_move / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_open_close"] = session_open_close
    out["session_move"] = session_move
    out["session_move_atr_ratio"] = session_move_atr_ratio
    out["hour"] = hour
    return out


def generate_signals(df, hora_entrada, hora_apertura, hora_salida, k_atr, atr_n):
    ind = indicators(df, hora_entrada, hora_apertura, hora_salida, k_atr, atr_n)

    atr = ind["atr"]
    session_move = ind["session_move"]
    session_open_close = ind["session_open_close"]
    hour = ind["hour"]

    valid_data = atr.notna() & session_open_close.notna()

    # No se compra si la sesión americana en curso ya subió más de
    # k_atr*ATR: se busca el traspaso de inventario, no la persecución
    # de un impulso alcista ya materializado.
    no_gran_subida = session_move <= (k_atr * atr)

    entries = (hour == hora_entrada) & no_gran_subida & valid_data

    exits = hour == hora_salida

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits