import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (12, 20, "int"),      # hora del día que coincide con el cierre de contado americano
    "n_barras": (2, 12, "int"),          # barras del último tramo diurno usadas para el rango high-low
    "umbral_cierre": (0.4, 0.95, "float"),  # posición relativa mínima del cierre dentro de ese rango
    "hold_bars": (4, 30, "int"),         # barras hasta la salida (reapertura del día siguiente)
}


def indicators(df, hora_cierre, n_barras, umbral_cierre, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango del último tramo diurno: máximo de highs y mínimo de lows de las
    # n_barras barras que terminan (incluyéndola) en la barra actual. Es
    # causal: solo usa la barra actual y anteriores.
    rng_high = high.rolling(window=n_barras, min_periods=n_barras).max()
    rng_low = low.rolling(window=n_barras, min_periods=n_barras).min()
    rng = rng_high - rng_low

    # Posición relativa del cierre dentro de ese rango: 1 = cierre en el
    # máximo del tramo, 0 = cierre en el mínimo. NaN cuando el rango es nulo
    # (barras planas) o aún no hay historia suficiente.
    rng_safe = rng.replace(0, np.nan)
    rel_pos = (close - rng_low) / rng_safe

    # Marca de la barra que coincide con la hora de cierre configurada.
    es_hora_cierre = pd.Series(
        (df.index.hour == hora_cierre).astype(int), index=df.index
    )

    out = pd.DataFrame(
        {
            "rng_high": rng_high,
            "rng_low": rng_low,
            "rng": rng,
            "rel_pos": rel_pos,
            "es_hora_cierre": es_hora_cierre,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, n_barras, umbral_cierre, hold_bars):
    ind = indicators(df, hora_cierre, n_barras, umbral_cierre, hold_bars)

    es_hora_cierre = ind["es_hora_cierre"].astype(bool)
    rango_valido = ind["rng"] > 0
    cierre_fuerte = ind["rel_pos"] > umbral_cierre

    entries = (es_hora_cierre & rango_valido & cierre_fuerte).fillna(False).astype(bool)

    # Salida al cierre de la barra hold_bars posterior a la entrada, que
    # coincide con la reapertura del contado americano del día siguiente.
    # shift(hold_bars) es causal: el valor en t proviene de la entrada en
    # t - hold_bars, nunca de información futura.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits