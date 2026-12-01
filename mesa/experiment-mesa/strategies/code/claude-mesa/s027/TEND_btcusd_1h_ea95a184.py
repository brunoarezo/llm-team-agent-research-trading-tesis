import numpy as np
import pandas as pd

PARAM_SPACE = {
    "c": (2, 8, "int"),
    "n": (50, 300, "int"),
    "hold": (30, 150, "int"),
}

OFFSET = 8          # desfase constante del techo (barras)
STOP_WINDOW = 72    # ventana constante de invalidacion (barras)
MAX_HOLD = 120       # techo absoluto de tenencia (barras)


def indicators(df, c, n, hold):
    close = df["close"]
    low = df["low"]

    # Techo C: maximo de cierres de una ventana de n barras que termina
    # OFFSET barras antes de la barra actual (congelado, sin usar futuro).
    roof = close.rolling(window=n, min_periods=n).max().shift(OFFSET)

    # Persistencia: cuantos cierres consecutivos (hasta la barra actual,
    # incluida) quedan por encima del techo congelado.
    above_roof = (close > roof).astype(float)
    above_roof = above_roof.where(roof.notna(), 0.0)
    persistence_count = above_roof.rolling(window=c, min_periods=c).sum()

    # Nivel de invalidacion S: minimo de minimos de una ventana constante
    # de STOP_WINDOW barras terminada en la barra actual.
    stop_level = low.rolling(window=STOP_WINDOW, min_periods=STOP_WINDOW).min()

    out = pd.DataFrame(
        {
            "roof": roof,
            "persistence_count": persistence_count,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, c, n, hold):
    ind = indicators(df, c, n, hold)

    close = df["close"].to_numpy()
    hour = df.index.hour.to_numpy()

    roof = ind["roof"].to_numpy()
    persistence_count = ind["persistence_count"].to_numpy()
    stop_level = ind["stop_level"].to_numpy()

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    valid_roof = ~np.isnan(roof)
    valid_persistence = ~np.isnan(persistence_count)
    valid_stop = ~np.isnan(stop_level)

    # Señal cruda: c cierres consecutivos por encima del techo congelado.
    # La barra de decision no puede ser la de las 00:00 del broker.
    entries_raw = (
        valid_roof
        & valid_persistence
        & valid_stop
        & (persistence_count >= c)
        & (hour != 0)
    )

    effective_hold = min(int(hold), MAX_HOLD)

    in_position = False
    frozen_stop = np.nan
    bars_held = 0

    for t in range(n_bars):
        if in_position:
            bars_held += 1
            if not np.isnan(frozen_stop) and close[t] < frozen_stop:
                exits[t] = True
                in_position = False
                frozen_stop = np.nan
                bars_held = 0
                continue
            if bars_held >= effective_hold:
                exits[t] = True
                in_position = False
                frozen_stop = np.nan
                bars_held = 0
                continue
        else:
            if entries_raw[t]:
                entries[t] = True
                in_position = True
                frozen_stop = stop_level[t]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits