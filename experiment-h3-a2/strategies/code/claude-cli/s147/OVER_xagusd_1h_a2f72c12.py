import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Estrategia: Prima de tenencia overnight en XAGUSD (1h)
# Compra al cierre de la sesión de contado americana y vende en la apertura
# asiática (o antes si se alcanza un objetivo de beneficio basado en ATR).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "hora_cierre": (15, 19, "int"),   # hora (0-23) de cierre del contado americano candidata
    "ma_n": (10, 50, "int"),          # periodo de la SMA usada como filtro de tendencia
    "hold_bars": (4, 12, "int"),      # barras de 1h mantenidas hasta la apertura asiática
    "tp_k": (0.5, 3.0, "float"),      # múltiplo de ATR(14) para el take-profit anticipado
}


def _atr14(df):
    """ATR causal de 14 periodos (Wilder simplificado con media simple)."""
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()
    return atr


def indicators(df, hora_cierre, ma_n, hold_bars, tp_k):
    close = df["close"]
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    atr = _atr14(df)
    tp_level = sma + tp_k * atr
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr14"] = atr
    out["tp_level"] = tp_level
    out["hour"] = hour
    out["is_close_hour"] = (hour == hora_cierre).astype(int)
    out["hold_bars_param"] = hold_bars
    return out


def generate_signals(df, hora_cierre, ma_n, hold_bars, tp_k):
    close = df["close"]
    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    atr = _atr14(df)
    tp_level = sma + tp_k * atr
    hour = df.index.hour

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_v = close.values
    sma_v = sma.values
    tp_v = tp_level.values

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if hour[i] == hora_cierre and not math.isnan(sma_v[i]) and close_v[i] > sma_v[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            tp_ok = (not math.isnan(tp_v[i])) and (close_v[i] > tp_v[i])
            if bars_in_position >= hold_bars or tp_ok:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits