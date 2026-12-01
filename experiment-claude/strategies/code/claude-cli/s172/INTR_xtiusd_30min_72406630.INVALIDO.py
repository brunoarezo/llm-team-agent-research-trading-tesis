import pandas as pd
import numpy as np

# Constante interna (no es un parámetro libre): número máximo de barras que se
# mantiene la posición abierta si la hora de salida no aparece ese día
# (huecos de datos, festivos, fin de sesión). 20 barras de 30 min = 10 horas,
# un tope muy por encima de la distancia típica entrada->salida intradía.
_HOLD_MAX_BARS = 20

PARAM_SPACE = {
    "session_open_slot": (0, 47, "int"),   # slot (0-47) de apertura de la sesión americana
    "entry_slot": (0, 47, "int"),          # slot (0-47) de la barra de entrada
    "exit_slot": (0, 47, "int"),           # slot (0-47) de la barra de salida
    "caida_min": (0.1, 3.0, "float"),      # caida minima exigida, en multiplos de ATR
    "atr_n": (5, 30, "int"),               # periodo del ATR
}


def _slot_of_day(index):
    # Slot de 30 minutos dentro del dia: 0 = 00:00, 1 = 00:30, ..., 47 = 23:30
    return index.hour * 2 + (index.minute // 30)


def indicators(df, session_open_slot, entry_slot, exit_slot, caida_min, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    slot = pd.Series(_slot_of_day(df.index), index=df.index)
    day = df.index.normalize()

    # Precio de apertura de la barra de apertura de la sesión americana,
    # propagado hacia adelante SOLO dentro del mismo dia (nunca cruza a dias
    # futuros ni usa datos de dias posteriores).
    open_at_session_start = open_.where(slot == session_open_slot)
    session_open_price = open_at_session_start.groupby(day).ffill()

    # Ultimo cierre ya cerrado (barra previa), nunca la barra actual.
    prev_close = close.shift(1)

    # Retorno acumulado (en unidades de precio) desde la apertura de la
    # sesion americana hasta la barra inmediatamente anterior a la actual.
    price_drop = prev_close - session_open_price

    # ATR causal: rango verdadero usando solo el cierre previo, y luego
    # desplazado una barra mas para usar unicamente ATR ya cerrado al
    # momento de decidir la entrada.
    prev_close_full = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close_full).abs(),
            (low - prev_close_full).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    threshold = -caida_min * atr_prev

    out = pd.DataFrame(index=df.index)
    out["slot"] = slot
    out["session_open_price"] = session_open_price
    out["prev_close"] = prev_close
    out["price_drop"] = price_drop
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["threshold"] = threshold
    return out


def generate_signals(df, session_open_slot, entry_slot, exit_slot, caida_min, atr_n):
    ind = indicators(
        df,
        session_open_slot=session_open_slot,
        entry_slot=entry_slot,
        exit_slot=exit_slot,
        caida_min=caida_min,
        atr_n=atr_n,
    )

    slot = ind["slot"]
    price_drop = ind["price_drop"]
    threshold = ind["threshold"]

    valid = price_drop.notna() & threshold.notna()
    entries = (slot == entry_slot) & valid & (price_drop < threshold)
    entries = entries.fillna(False)

    # Salida: en la barra cuya hora de apertura es exit_slot, o tras
    # _HOLD_MAX_BARS barras desde la ultima entrada si esa hora no aparece.
    entry_positions = entries.astype(int).cumsum()
    bars_since_entry = df.groupby(entry_positions).cumcount()

    exit_slot_hit = slot == exit_slot
    hold_fallback = (entry_positions > 0) & (bars_since_entry >= _HOLD_MAX_BARS)

    exits = (exit_slot_hit | hold_fallback).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits