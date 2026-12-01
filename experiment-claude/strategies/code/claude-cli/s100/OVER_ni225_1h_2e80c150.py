import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_global": (4, 16, "int"),          # barras horarias que cubren el tramo americano previo
    "n_trend": (10, 60, "int"),          # nº de cierres (a la hora de cierre de Tokio) para la SMA de tendencia
    "hora_cierre_tokio": (12, 18, "int"),   # hora local (JST) del cierre del contado en Tokio (~15)
    "hora_apertura_tokio": (6, 12, "int"),  # hora local (JST) de la apertura del contado en Tokio (~9)
    "hold_max": (12, 36, "int"),         # barras máximas manteniendo la posición si no aparece la apertura
}


def indicators(df, n_global, n_trend, hora_cierre_tokio, hora_apertura_tokio, hold_max):
    close = df["close"]
    hour = df.index.hour

    # Retorno del tramo global previo (bloque horario americano anterior al cierre de Tokio)
    global_return = close / close.shift(n_global) - 1.0

    # Serie "diaria" de cierres tomados exactamente en la hora de cierre de Tokio
    is_close_hour = pd.Series(hour == hora_cierre_tokio, index=df.index)
    is_open_hour = pd.Series(hour == hora_apertura_tokio, index=df.index)

    close_at_hour = close.where(is_close_hour)
    compact = close_at_hour.dropna()
    compact_sma = compact.rolling(n_trend, min_periods=n_trend).mean()

    sma_trend = pd.Series(np.nan, index=df.index)
    if len(compact_sma) > 0:
        sma_trend.loc[compact_sma.index] = compact_sma.values

    out = pd.DataFrame(
        {
            "global_return": global_return,
            "sma_trend": sma_trend,
            "close_at_hour": close_at_hour,
            "is_close_hour": is_close_hour.astype(float),
            "is_open_hour": is_open_hour.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_global, n_trend, hora_cierre_tokio, hora_apertura_tokio, hold_max):
    ind = indicators(df, n_global, n_trend, hora_cierre_tokio, hora_apertura_tokio, hold_max)

    raw_entry = (
        (ind["is_close_hour"] > 0)
        & (ind["global_return"] > 0)
        & (df["close"] > ind["sma_trend"])
    )
    raw_entry = raw_entry.fillna(False).to_numpy()

    is_open_vals = (ind["is_open_hour"] > 0).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if is_open_vals[i] or bars_in_position >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_position = 0

        if not in_position and raw_entry[i]:
            entries[i] = True
            in_position = True
            bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits