import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 120, "int"),
    "hold_bars": (2, 30, "int"),
}


def indicators(df, ma_n, hold_bars):
    close = df["close"]

    # Media móvil larga sobre la misma serie de barras de 4h (causal: solo usa
    # el propio close y datos pasados dentro de la ventana).
    ma_long = close.rolling(window=ma_n, min_periods=ma_n).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Serie de "cierre de viernes": NaN en cualquier barra que no sea viernes,
    # y se propaga hacia adelante con ffill (que solo usa valores pasados) para
    # que en cualquier barra posterior (incluida la del lunes) se conozca el
    # último cierre de viernes ya confirmado, sin mirar al futuro.
    friday_close = close.where(dow == 4).ffill()
    friday_ma = ma_long.where(dow == 4).ffill()

    out = pd.DataFrame(index=df.index)
    out["ma_long"] = ma_long
    out["last_friday_close"] = friday_close
    out["last_friday_ma"] = friday_ma
    out["friday_above_ma"] = (friday_close > friday_ma).astype(float)
    return out


def generate_signals(df, ma_n, hold_bars):
    close = df["close"]
    dow = pd.Series(df.index.dayofweek, index=df.index)

    ma_long = close.rolling(window=ma_n, min_periods=ma_n).mean()
    friday_close = close.where(dow == 4).ffill()
    friday_ma = ma_long.where(dow == 4).ffill()
    regime_ok = (friday_close > friday_ma).fillna(False)

    # Primera barra de 4h de cada día de trading: se detecta comparando la
    # fecha de la barra actual con la de la barra inmediatamente anterior
    # (shift(1), es decir, información ya pasada). No se usa ninguna barra
    # futura para decidir si una barra es "la primera del día".
    bar_date = pd.Series(df.index.normalize(), index=df.index)
    is_new_day = bar_date.ne(bar_date.shift(1))
    is_monday_first_bar = is_new_day & (dow == 0)

    entries = (is_monday_first_bar & regime_ok).fillna(False)

    # Salida por hold fijo: se cierra exactamente hold_bars barras después de
    # cada entrada. shift(hold_bars) con desplazamiento positivo solo trae
    # información pasada (la propia entrada) hacia una posición futura de la
    # serie, por lo que no introduce look-ahead.
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits