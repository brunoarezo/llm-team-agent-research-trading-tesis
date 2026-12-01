import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 20, "int"),
    "rango_mult": (0.3, 1.2, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (4, 24, "int"),
}


def indicators(df, hora_entrada, rango_mult, atr_n, hold_bars):
    bar_range = df["high"] - df["low"]

    # Media de rango de las ultimas atr_n barras, excluyendo la barra actual
    # (shift(1) evita usar informacion de la barra en curso).
    avg_range_prior = bar_range.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    threshold = rango_mult * avg_range_prior

    hour = df.index.hour.to_series(index=df.index)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range_prior"] = avg_range_prior
    out["threshold"] = threshold
    out["hour"] = hour
    out["is_entry_hour"] = (hour == hora_entrada).astype(int)
    out["range_contained"] = (bar_range < threshold).astype(int)

    return out


def generate_signals(df, hora_entrada, rango_mult, atr_n, hold_bars):
    ind = indicators(df, hora_entrada, rango_mult, atr_n, hold_bars)

    valid = ind["avg_range_prior"].notna()

    entries = (
        (ind["hour"] == hora_entrada)
        & (ind["bar_range"] < ind["threshold"])
        & valid
    )
    entries = entries.fillna(False)

    # Salida mecanica: hold_bars barras despues de cada entrada (cruza el
    # rollover y entra en la sesion asiatica siguiente). shift positivo solo
    # mira hacia atras, no introduce informacion futura.
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits