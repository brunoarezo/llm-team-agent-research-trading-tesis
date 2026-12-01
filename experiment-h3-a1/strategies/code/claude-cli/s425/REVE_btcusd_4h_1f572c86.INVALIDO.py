import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_atr": (0.5, 3.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_bars": (3, 20, "int"),
}

_EPS = 1e-9


def indicators(df, drop_atr, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # ATR(50) con true range clásico (sin usar datos futuros)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr50 = tr.rolling(window=50, min_periods=50).mean()

    # Mínimo de las últimas 20 barras, incluyendo la barra actual (no futuro)
    low_min20 = low.rolling(window=20, min_periods=20).min()

    # Mediana del volumen (proxy de tics) de las últimas 50 barras
    vol_median50 = volume.rolling(window=50, min_periods=50).median()

    drop_amount = prev_close - low  # > 0 si low perfora por debajo del cierre previo
    vol_ratio = volume / (vol_median50 + _EPS)
    close_pos = (close - low) / (high - low + _EPS)

    out = pd.DataFrame(
        {
            "atr50": atr50,
            "low_min20": low_min20,
            "vol_median50": vol_median50,
            "drop_amount": drop_amount,
            "drop_threshold": drop_atr * atr50,
            "vol_ratio": vol_ratio,
            "vol_threshold": vol_mult,
            "close_pos": close_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_atr, vol_mult, hold_bars):
    ind = indicators(df, drop_atr, vol_mult, hold_bars)

    low = df["low"]
    high = df["high"]
    close = df["close"]

    # (1) Perforación violenta: cae más que drop_atr*ATR respecto del cierre previo
    #     Y el mínimo de la barra es el mínimo de las últimas 20 barras.
    cond_perforacion = ind["drop_amount"] > ind["drop_threshold"]
    cond_nuevo_minimo = low <= (ind["low_min20"] + _EPS)

    # (2) Ejecución forzada: pico de volumen (proxy de tics) vs mediana de 50 barras
    cond_volumen = ind["vol_ratio"] > vol_mult

    # (3) Absorción consumada: el cierre recupera por encima del punto medio del rango
    cond_absorcion = ind["close_pos"] > 0.5

    signal = cond_perforacion & cond_nuevo_minimo & cond_volumen & cond_absorcion
    signal = signal.fillna(False)

    # Entrada en la apertura de la barra siguiente a la señal
    raw_entries = signal.shift(1).fillna(False).to_numpy()

    n = len(df)
    low_vals = low.to_numpy()
    close_vals = close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    sig_low = None

    for t in range(n):
        exited_this_bar = False

        if in_position:
            bars_since = t - entry_idx
            invalidated = close_vals[t] < sig_low
            time_stop = bars_since >= hold_bars
            if invalidated or time_stop:
                exits_arr[t] = True
                exited_this_bar = True
                in_position = False

        if (not in_position) and raw_entries[t] and t >= 1 and not exited_this_bar:
            entries_arr[t] = True
            in_position = True
            entry_idx = t
            sig_low = low_vals[t - 1]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits