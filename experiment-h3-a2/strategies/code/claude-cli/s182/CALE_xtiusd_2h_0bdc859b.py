import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_inicio": (6, 20, "int"),      # hora local de inicio de la ventana americana
    "vent_barras": (1, 6, "int"),       # nº de barras de 2h que dura la ventana
    "cierre_frac": (0.1, 0.5, "float"), # umbral de cuartil inferior del cierre dentro del rango
    "rango_mult": (1.0, 3.0, "float"),  # múltiplo sobre el rango medio de 20 barras
    "hold_bars": (2, 10, "int"),        # nº de barras que se mantiene la posición
}


def indicators(df, hora_inicio, vent_barras, cierre_frac, rango_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rng = high - low
    rng_safe = rng.replace(0, np.nan)

    close_frac = (close - low) / rng_safe
    ret = close - open_
    range_avg20 = rng.rolling(20, min_periods=20).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)
    ventana_fin = hora_inicio + vent_barras * 2

    in_window = ((dow == 2) | (dow == 3)) & (hour >= hora_inicio) & (hour < ventana_fin)

    out = pd.DataFrame(
        {
            "close_frac": close_frac,
            "ret": ret,
            "range": rng,
            "range_avg20": range_avg20,
            "in_window": in_window.astype(int),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_inicio, vent_barras, cierre_frac, rango_mult, hold_bars):
    ind = indicators(df, hora_inicio, vent_barras, cierre_frac, rango_mult, hold_bars)

    n = len(df)
    high = df["high"].to_numpy()
    close_frac = ind["close_frac"].to_numpy()
    ret = ind["ret"].to_numpy()
    rng = ind["range"].to_numpy()
    range_avg = ind["range_avg20"].to_numpy()
    in_window = ind["in_window"].to_numpy().astype(bool)

    valid = ~(np.isnan(close_frac) | np.isnan(range_avg))
    signal = np.zeros(n, dtype=bool)
    signal[valid] = (
        in_window[valid]
        & (close_frac[valid] < cierre_frac)
        & (ret[valid] < 0)
        & (rng[valid] > rango_mult * range_avg[valid])
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    signal_high = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_bar
            if high[i] > signal_high:
                exits[i] = True
                in_position = False
                continue
            if bars_since_entry >= hold_bars - 1:
                exits[i] = True
                in_position = False
                continue
        else:
            if i >= 1 and signal[i - 1]:
                entries[i] = True
                in_position = True
                entry_bar = i
                signal_high = high[i - 1]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s