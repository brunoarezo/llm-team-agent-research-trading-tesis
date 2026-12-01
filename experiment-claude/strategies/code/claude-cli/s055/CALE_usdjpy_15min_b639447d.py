import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "fix_bar_offset": (1, 8, "int"),      # barras de 15min antes de la barra que cubre la fijación de Tokio (00:55 UTC)
    "atr_n": (5, 30, "int"),              # ventana del ATR usado como escala de volatilidad
    "min_prev_move": (2.0, 15.0, "float"),# umbral: magnitud del movimiento previo de 96 barras, en múltiplos de ATR
    "hold_bars": (1, 3, "int"),           # barras hasta la salida (horizonte corto, dentro/justo tras la ventana de fijación)
}

# La fijación de Tokio ocurre a las 9:55 JST = 00:55 UTC. Con barras de 15min
# ancladas en :00/:15/:30/:45, la barra que CONTIENE ese instante es la que
# abre a las 00:45 UTC (cubre 00:45-01:00 UTC). Se usa como referencia fija.
_FIX_BAR_MINUTES = 0 * 60 + 45
_PREV_WINDOW = 96  # 96 barras de 15min = 24h, "sesión anterior completa"


def _entry_time_of_day(fix_bar_offset):
    total = (_FIX_BAR_MINUTES - 15 * fix_bar_offset) % 1440
    return total // 60, total % 60


def indicators(df, fix_bar_offset, atr_n, min_prev_move, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Movimiento de la sesión anterior completa: cierre actual vs cierre de
    # hace 96 barras (24h). Ambos valores son conocidos al cierre de la barra
    # actual, sin usar información futura.
    price_move = close - close.shift(_PREV_WINDOW)
    threshold = min_prev_move * atr

    entry_hour, entry_minute = _entry_time_of_day(fix_bar_offset)
    is_entry_time = (
        (df.index.hour == entry_hour) & (df.index.minute == entry_minute)
    ).astype(float)
    is_weekday = (df.index.dayofweek < 5).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["price_move"] = price_move
    out["threshold"] = threshold
    out["is_entry_time"] = is_entry_time
    out["is_weekday"] = is_weekday
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, fix_bar_offset, atr_n, min_prev_move, hold_bars):
    ind = indicators(df, fix_bar_offset, atr_n, min_prev_move, hold_bars)

    is_entry_time = ind["is_entry_time"] > 0.5
    is_weekday = ind["is_weekday"] > 0.5
    prev_move_negative = ind["price_move"] < 0
    prev_move_large = ind["price_move"].abs() > ind["threshold"]

    entries = (
        is_entry_time
        & is_weekday
        & prev_move_negative
        & prev_move_large
    ).fillna(False)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    entries = entries.astype(bool)

    return entries, exits