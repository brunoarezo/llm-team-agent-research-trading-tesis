import pandas as pd
import numpy as np
import math

# Hora fija (UTC) de apertura de la sesión americana en el activo (~9:30 ET).
# No se expone como parámetro libre porque define la referencia estructural
# de la sesión, no un umbral de calibración de la tesis.
HORA_APERTURA_US = 13

PARAM_SPACE = {
    "hora_cierre_us": (18, 23, "int"),   # hora UTC del cierre de la sesión americana
    "hora_salida": (0, 6, "int"),        # hora UTC de apertura líquida Tokio/Londres temprano
    "atr_n": (5, 30, "int"),             # periodo del ATR (proxy de volatilidad)
    "vol_win": (48, 480, "int"),         # ventana (en barras horarias) para el percentil de volatilidad
    "pct_vol": (0.3, 0.9, "float"),      # percentil máximo de volatilidad aceptado (no-pánico)
}


def indicators(df, hora_cierre_us, hora_salida, atr_n, vol_win, pct_vol):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # True range y ATR causales (suavizado de Wilder vía EWM, adjust=False).
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_n, adjust=False, min_periods=atr_n).mean()
    atr_norm = atr / close

    # Umbral de volatilidad: percentil pct_vol de atr_norm en las últimas
    # vol_win barras, calculado únicamente con datos pasados y presentes.
    vol_threshold = atr_norm.rolling(window=vol_win, min_periods=vol_win).quantile(pct_vol)

    # Precio de referencia de apertura de la sesión americana, propagado
    # hacia adelante solo con información ya conocida (ffill causal).
    hour = df.index.hour
    us_open_price = close.where(hour == HORA_APERTURA_US)
    us_open_price = us_open_price.ffill()

    session_return = close / us_open_price - 1.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_norm"] = atr_norm
    out["vol_threshold"] = vol_threshold
    out["us_open_price"] = us_open_price
    out["session_return"] = session_return
    return out


def generate_signals(df, hora_cierre_us, hora_salida, atr_n, vol_win, pct_vol):
    ind = indicators(df, hora_cierre_us, hora_salida, atr_n, vol_win, pct_vol)

    hour = df.index.hour
    is_close_bar = hour == hora_cierre_us
    is_exit_bar = hour == hora_salida

    session_negative = ind["session_return"] < 0
    vol_ok = ind["atr_norm"] < ind["vol_threshold"]

    entries = is_close_bar & session_negative & vol_ok
    entries = entries.fillna(False).astype(bool)

    exits = pd.Series(is_exit_bar, index=df.index)
    exits = exits.fillna(False).astype(bool)

    return entries, exits