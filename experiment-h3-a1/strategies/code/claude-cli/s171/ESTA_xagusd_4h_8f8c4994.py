import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Calendario intradía por día de la semana en XAGUSD 4h
#
# Tesis: la cobertura industrial/física de la plata se concentra en la parte
# central de la semana (solape de liquidez Londres/Nueva York), generando un
# flujo de cobertura sistemático que un proveedor de liquidez puede capturar
# entrando en la barra de 4h correspondiente a ese día/hora y manteniendo la
# posición un número fijo de barras. La salida es puramente temporal.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),        # 0=lunes ... 4=viernes, día objetivo de entrada
    "entry_hour_idx": (0, 5, "int"),   # slot de 4h dentro del día (hour // 4), 0..5
    "lookback": (5, 60, "int"),        # nº de barras 4h cerradas para el retorno acumulado
    "ret_floor": (0.01, 0.20, "float"),# umbral de caída máxima tolerada (fracción, ej 0.10=10%)
    "hold_bars": (2, 24, "int"),       # nº de barras 4h que se mantiene la posición
}


def indicators(df, entry_dow, entry_hour_idx, lookback, ret_floor, hold_bars):
    entry_dow = int(entry_dow)
    entry_hour_idx = int(entry_hour_idx)
    lookback = int(lookback)
    hold_bars = int(hold_bars)

    close = df["close"]

    # Día de la semana y "slot" horario de 4h de cada barra, usando solo su
    # propio timestamp (no requiere ver el resto de la serie).
    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour_slot = pd.Series(df.index.hour // 4, index=df.index).astype(float)

    # Retorno acumulado de las 'lookback' barras previas YA CERRADAS antes de
    # la barra actual: usa close.shift(1) como referencia más reciente, de
    # modo que nunca se toca la barra en curso ni el futuro.
    prev_close = close.shift(1)
    ref_close = prev_close.shift(lookback)
    ret_lookback = (prev_close / ref_close) - 1.0

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour_slot"] = hour_slot
    out["ret_lookback"] = ret_lookback
    out["ret_floor_neg"] = -float(ret_floor)
    return out


def generate_signals(df, entry_dow, entry_hour_idx, lookback, ret_floor, hold_bars):
    entry_dow = int(entry_dow)
    entry_hour_idx = int(entry_hour_idx)
    lookback = int(lookback)
    hold_bars = int(hold_bars)

    ind = indicators(df, entry_dow, entry_hour_idx, lookback, ret_floor, hold_bars)

    dow_match = ind["dow"] == entry_dow
    hour_match = ind["hour_slot"] == entry_hour_idx
    ret_ok = ind["ret_lookback"] > (-float(ret_floor))
    ret_ok = ret_ok.fillna(False)

    entries = (dow_match & hour_match & ret_ok).fillna(False).astype(bool)

    # Salida puramente temporal: hold_bars barras de 4h después de la entrada.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits