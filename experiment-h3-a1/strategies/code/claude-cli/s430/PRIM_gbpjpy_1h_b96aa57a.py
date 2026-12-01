import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "hold_bars": (3, 16, "int"),
    "trend_len": (100, 1200, "int"),
}


def indicators(df, entry_hour, hold_bars, trend_len):
    close = df["close"]

    # Media larga del cierre: distingue "modo reposición" (carry por encima de
    # su tendencia) de "modo liquidación" (carry por debajo de su tendencia).
    trend_sma = close.rolling(window=trend_len, min_periods=trend_len).mean()

    # Hora local de la barra, para ubicar el arranque de la franja de Tokio.
    bar_hour = pd.Series(df.index.hour, index=df.index)

    # Distancia del cierre respecto a su media larga, en valor continuo
    # (no solo el booleano por encima/por debajo).
    dist_to_trend = close - trend_sma

    out = pd.DataFrame(
        {
            "close": close,
            "trend_sma": trend_sma,
            "dist_to_trend": dist_to_trend,
            "bar_hour": bar_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour, hold_bars, trend_len):
    ind = indicators(df, entry_hour, hold_bars, trend_len)

    is_entry_hour = ind["bar_hour"] == entry_hour
    is_reposicion = ind["close"] > ind["trend_sma"]
    # Mientras la media larga no esté formada no hay señal posible.
    trend_ready = ind["trend_sma"].notna()

    entries = (is_entry_hour & is_reposicion & trend_ready).fillna(False).astype(bool)

    # Salida puramente temporal: hold_bars barras después de cada entrada.
    # Desplazar hacia adelante (shift positivo) solo trae información de
    # barras PASADAS a la fila actual, nunca del futuro.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    entries = entries & ~exits  # por si coincidieran en la misma barra

    return entries, exits