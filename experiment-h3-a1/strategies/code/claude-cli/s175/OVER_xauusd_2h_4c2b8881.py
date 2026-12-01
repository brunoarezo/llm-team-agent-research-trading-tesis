import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (18, 23, "int"),
    "atr_n": (5, 30, "int"),
    "rango_pct": (0.10, 0.60, "float"),
    "hold_bars": (3, 12, "int"),
}


def indicators(df, hora_cierre, atr_n, rango_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_mean = true_range.rolling(atr_n, min_periods=atr_n).mean()
    ratio = atr_mean / close

    # Percentil rango_pct del ratio, calculado solo con las 250 observaciones
    # previas ya cerradas (ventana móvil hacia atrás, sin centrar).
    threshold = ratio.rolling(250, min_periods=250).quantile(rango_pct)

    is_session_close = (df.index.hour == hora_cierre).astype(float)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_mean"] = atr_mean
    out["ratio"] = ratio
    out["threshold"] = threshold
    out["is_session_close"] = is_session_close
    return out


def generate_signals(df, hora_cierre, atr_n, rango_pct, hold_bars):
    ind = indicators(df, hora_cierre, atr_n, rango_pct, hold_bars)

    cond_session = ind["is_session_close"] > 0.5
    cond_rango_contenido = ind["ratio"] < ind["threshold"]

    entries = (cond_session & cond_rango_contenido).fillna(False).astype(bool)

    # Cierra hold_bars barras de 2h después de cada entrada, sin condición
    # discrecional adicional.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits