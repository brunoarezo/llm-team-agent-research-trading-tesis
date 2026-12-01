import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 6, "int"),
    "hora_bloque": (0, 23, "int"),
    "ma_filtro": (5, 60, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, dia_entrada, hora_bloque, ma_filtro, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma_filtro"] = ma
    out["dow"] = dow
    out["hour"] = hour
    out["close_above_ma_prev"] = (close.shift(1) > ma.shift(1)).astype(float)
    return out


def generate_signals(df, dia_entrada, hora_bloque, ma_filtro, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    dow = df.index.dayofweek
    hour = df.index.hour

    is_target_day = pd.Series(dow == dia_entrada, index=df.index)
    is_target_hour = pd.Series(hour == hora_bloque, index=df.index)

    # Filtro estructural: el cierre de la barra PREVIA debe estar por encima
    # de su media movil (no se compra iliquidez en mercado bajista estructural).
    trend_ok = (close.shift(1) > ma.shift(1))

    entries = is_target_day & is_target_hour & trend_ok
    entries = entries.fillna(False)

    # Salida a horizonte fijo: hold_bars barras despues de cada entrada.
    exits = entries.shift(hold_bars).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits