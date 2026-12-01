import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lead_bars": (1, 8, "int"),
    "hold_bars": (1, 8, "int"),
    "k_atr": (0.1, 2.0, "float"),
    "atr_period": (5, 30, "int"),
    "fix_hour": (13, 16, "int"),
}


def _minutes_from_open(df):
    idx = df.index
    return idx.hour * 60 + idx.minute


def indicators(df, lead_bars, hold_bars, k_atr, atr_period, fix_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # ATR diario (Wilder simplificado) usando barras intradía, sin mirar al futuro
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Retorno acumulado del día hasta la barra actual (ancla = apertura de la
    # sesión de calendario, usando el primer close de cada día natural)
    day_key = df.index.normalize()
    day_first_close = close.groupby(day_key).transform("first")
    cum_return = close - day_first_close

    # Minutos del día y minuto objetivo de la barra fixing (hh:00)
    minutes = _minutes_from_open(df)
    fix_minute = fix_hour * 60

    # Distancia en minutos hasta la barra de fixing (positiva antes, negativa
    # después); se usa solo para localizar la barra de entrada, no como señal
    minutes_to_fix = fix_minute - minutes

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_return"] = cum_return
    out["minutes_to_fix"] = minutes_to_fix
    out["threshold"] = -k_atr * atr
    return out


def generate_signals(df, lead_bars, hold_bars, k_atr, atr_period, fix_hour):
    ind = indicators(df, lead_bars, hold_bars, k_atr, atr_period, fix_hour)
    close = df["close"]

    minutes = _minutes_from_open(df)
    fix_minute = fix_hour * 60
    bar_size = 15

    # Barra de entrada: exactamente lead_bars barras de 15min antes del fixing
    entry_minute = fix_minute - lead_bars * bar_size
    is_entry_slot = minutes == (entry_minute % (24 * 60))

    # Condición de precio deprimido respecto al ATR diario
    depressed = ind["cum_return"] < ind["threshold"]

    entries = (is_entry_slot & depressed).fillna(False)

    # Salida: hold_bars barras de 15min después de la entrada.
    # Se localiza desplazando hacia adelante el flag de entrada usando
    # únicamente información pasada (shift positivo, sin mirar al futuro).
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits