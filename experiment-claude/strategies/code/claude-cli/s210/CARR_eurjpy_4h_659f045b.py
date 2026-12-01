import numpy as np
import pandas as pd

PARAM_SPACE = {
    "tendencia_n": (10, 100, "int"),
    "retro_n": (3, 25, "int"),
    "retro_pct": (0.1, 0.6, "float"),
    "hold_bars": (2, 15, "int"),
    "hora_devengo": (0, 23, "int"),
}


def indicators(df, tendencia_n, retro_n, retro_pct, hold_bars, hora_devengo):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    roll_max = high.rolling(window=retro_n, min_periods=retro_n).max()
    roll_min = low.rolling(window=retro_n, min_periods=retro_n).min()
    rango = roll_max - roll_min

    # Retroceso desde el máximo reciente, normalizado por el rango del tramo.
    retroceso = (roll_max - close) / rango.replace(0.0, np.nan)

    # Distancia (en horas) desde el inicio de la barra actual hasta el corte
    # de devengo diario; usa únicamente el timestamp propio de la barra,
    # nunca información de barras futuras.
    hour_of_bar = pd.Series(df.index.hour, index=df.index)
    horas_hasta_devengo = (hora_devengo - hour_of_bar) % 24
    es_barra_devengo = (horas_hasta_devengo < 4).astype(float)

    out = pd.DataFrame(
        {
            "sma_tendencia": sma_tendencia,
            "roll_max": roll_max,
            "roll_min": roll_min,
            "rango": rango,
            "retroceso": retroceso,
            "horas_hasta_devengo": horas_hasta_devengo,
            "es_barra_devengo": es_barra_devengo,
        },
        index=df.index,
    )
    return out


def generate_signals(df, tendencia_n, retro_n, retro_pct, hold_bars, hora_devengo):
    ind = indicators(
        df,
        tendencia_n=tendencia_n,
        retro_n=retro_n,
        retro_pct=retro_pct,
        hold_bars=hold_bars,
        hora_devengo=hora_devengo,
    )

    close = df["close"]

    cond_tendencia = close > ind["sma_tendencia"]
    cond_retroceso = ind["retroceso"] < retro_pct
    cond_devengo = ind["es_barra_devengo"] > 0.5

    entries = (cond_tendencia & cond_retroceso & cond_devengo).fillna(False)
    entries = entries.astype(bool)

    # Salida puramente temporal: hold_bars barras después de cada entrada.
    # shift(hold_bars) con hold_bars > 0 solo mira hacia atrás en el tiempo,
    # nunca hacia adelante.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits