import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d": (5, 45, "int"),
    "k": (1, 8, "int"),
    "g": (10, 70, "int"),
    "h": (5, 16, "int"),
}


def indicators(df, d, k, g, h):
    close = df["close"]
    ref_close = close.shift(k)

    # Concesión: variación en bps respecto al cierre de k barras atrás.
    concession_bps = (close - ref_close) / ref_close * 10000.0

    # Umbral de entrada expresado como precio (solo informativo/continuo).
    entry_threshold_price = ref_close * (1 - d / 10000.0)

    # Objetivo de ganancia expresado en bps (constante por fila, pero
    # expuesto para poder auditar el parámetro).
    target_bps = pd.Series(g, index=df.index, dtype=float)

    hour = pd.Series(df.index.hour, index=df.index)
    weekday = pd.Series(df.index.weekday, index=df.index)
    max_hold = pd.Series(h, index=df.index, dtype=float)

    return pd.DataFrame(
        {
            "close": close,
            "ref_close": ref_close,
            "concession_bps": concession_bps,
            "entry_threshold_price": entry_threshold_price,
            "target_bps": target_bps,
            "hour": hour,
            "weekday": weekday,
            "max_hold": max_hold,
        }
    )


def generate_signals(df, d, k, g, h):
    close = df["close"].values
    idx = df.index
    n = len(df)

    hour = idx.hour
    weekday = idx.weekday  # lunes=0 ... viernes=4

    ref_close = df["close"].shift(k).values

    cond_hour = np.isin(hour, [17, 18])
    cond_weekday = weekday != 4
    with np.errstate(invalid="ignore"):
        cond_price = close <= ref_close * (1 - d / 10000.0)
    cond_valid = ~np.isnan(ref_close)

    entry_cond = cond_hour & cond_weekday & cond_price & cond_valid

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                bars_held = 0
        else:
            bars_held += 1
            target_price = entry_price * (1 + g / 10000.0)
            if close[i] >= target_price or bars_held >= h:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s