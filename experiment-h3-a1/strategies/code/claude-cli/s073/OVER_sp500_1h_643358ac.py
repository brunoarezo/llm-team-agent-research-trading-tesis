import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (10, 22, "int"),      # hora (0-23) de la barra de cierre de la sesión de contado
    "hora_apertura": (2, 16, "int"),     # hora (0-23) de la barra de reapertura de la sesión de contado
    "atr_n": (5, 30, "int"),             # nº de barras para el ATR de referencia
    "rango_min": (0.5, 3.0, "float"),    # umbral mínimo de rango_sesion / ATR para entrar
    "hold_bars": (0, 8, "int"),          # barras adicionales de espera tras la barra de reapertura
}


def indicators(df, hora_cierre, hora_apertura, atr_n, rango_min, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    hour = df.index.hour

    # Longitud de la sesión de contado en nº de barras (1h), incluyendo apertura y cierre.
    sess_len = int(hora_cierre - hora_apertura) % 24
    if sess_len <= 0:
        sess_len = 1
    sess_len = sess_len + 1

    # Rango de la sesión de contado ya completada: ventana móvil que termina en la barra actual,
    # nunca mira hacia adelante.
    session_high = high.rolling(window=sess_len, min_periods=sess_len).max()
    session_low = low.rolling(window=sess_len, min_periods=sess_len).min()
    session_range = session_high - session_low

    # ATR clásico con datos pasados (shift(1) sobre el cierre anterior).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    rango_ratio = session_range / atr.replace(0, np.nan)

    is_close_bar = (hour == (int(hora_cierre) % 24)).astype(int)
    is_open_bar = (hour == (int(hora_apertura) % 24)).astype(int)

    out = pd.DataFrame(index=df.index)
    out["session_range"] = session_range
    out["atr"] = atr
    out["rango_ratio"] = rango_ratio
    out["is_close_bar"] = is_close_bar
    out["is_open_bar"] = is_open_bar
    return out


def generate_signals(df, hora_cierre, hora_apertura, atr_n, rango_min, hold_bars):
    ind = indicators(df, hora_cierre, hora_apertura, atr_n, rango_min, hold_bars)

    is_close_bar = ind["is_close_bar"] == 1
    is_open_bar = ind["is_open_bar"] == 1
    rango_ratio = ind["rango_ratio"]

    # Entrada: cierre de la barra de cierre de contado, solo si el rango de esa sesión
    # ya completada (normalizado por el ATR) superó el umbral. Información puramente pasada.
    entries = (is_close_bar & (rango_ratio > rango_min)).fillna(False).astype(bool)

    # Salida: cierre de la barra de reapertura de contado del día siguiente, retrasada
    # hold_bars barras. shift positivo = solo usa información ya conocida (retardo, no adelanto).
    exits = is_open_bar.shift(int(hold_bars), fill_value=False).fillna(False).astype(bool)

    return entries, exits