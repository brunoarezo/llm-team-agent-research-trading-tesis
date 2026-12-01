import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_range": (5, 40, "int"),
    "lower_pct": (0.05, 0.25, "float"),
    "range_mult": (1.0, 2.0, "float"),
    "atr_mult": (0.5, 2.0, "float"),
    "max_hold": (4, 16, "int"),
}


def indicators(df, n_range, lower_pct, range_mult, atr_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de las ultimas n_range barras (incluye la barra actual, ya cerrada)
    range_high = high.rolling(window=n_range, min_periods=n_range).max()
    range_low = low.rolling(window=n_range, min_periods=n_range).min()
    range_span = range_high - range_low

    # Posicion del cierre dentro del rango: 0 = extremo inferior, 1 = extremo superior
    close_pos = (close - range_low) / range_span.replace(0, np.nan)

    # Rango de la barra actual vs mediana del rango de las ultimas n_range barras
    bar_range = high - low
    median_range = bar_range.rolling(window=n_range, min_periods=n_range).median()

    # ATR simple sobre n_range barras
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_range, min_periods=n_range).mean()

    # Media movil simple de n_range barras (usada como referencia de salida)
    sma = close.rolling(window=n_range, min_periods=n_range).mean()

    out = pd.DataFrame(
        {
            "range_high": range_high,
            "range_low": range_low,
            "close_pos": close_pos,
            "bar_range": bar_range,
            "median_range": median_range,
            "atr": atr,
            "sma": sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_range, lower_pct, range_mult, atr_mult, max_hold):
    ind = indicators(df, n_range, lower_pct, range_mult, atr_mult, max_hold)

    close = df["close"]
    low = df["low"]
    hour = df.index.hour

    # Ventana horaria del fixing / cierre europeo (15:00-18:00 UTC)
    hour_ok = (hour >= 15) & (hour <= 18)

    raw_entry = (
        (ind["close_pos"] < lower_pct)
        & (ind["bar_range"] >= range_mult * ind["median_range"])
        & hour_ok
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    low_vals = low.values
    sma_vals = ind["sma"].values
    atr_vals = ind["atr"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_low - atr_mult * entry_atr
            exit_now = (
                (close_vals[i] > sma_vals[i])
                or (bars_held >= max_hold)
                or (close_vals[i] < stop_level)
            )
            if exit_now:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and raw_entry_vals[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_low = low_vals[i]
            entry_atr = atr_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s