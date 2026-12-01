import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),      # periodo del ATR (normaliza el rango) y de la media móvil de salida
    "k_exp": (1.0, 3.0, "float"), # umbral de expansión de rango normalizado
    "n_tics": (5, 30, "int"),     # ventana para la mediana móvil de tics (volumen)
    "hold_bars": (5, 30, "int"),  # barras máximas en posición
}


def indicators(df, n_atr, k_exp, n_tics, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True range clásico y su media (ATR) usando solo información hasta la barra actual.
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    # Rango de la barra normalizado por el ATR.
    range_norm = (high - low) / atr

    # Actividad de tics (proxy: volumen) y su mediana móvil de las últimas n_tics barras.
    tick_median = volume.rolling(window=n_tics, min_periods=n_tics).median()

    # Posición relativa del cierre dentro del rango de la barra (0 = low, 1 = high).
    bar_range = high - low
    close_pos = (close - low) / bar_range.replace(0.0, np.nan)

    # Media móvil de precio (mismo periodo que el ATR) para la salida por reversión.
    sma_close = close.rolling(window=n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "range_norm": range_norm,
            "tick_median": tick_median,
            "volume": volume,
            "close_pos": close_pos,
            "sma_close": sma_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, k_exp, n_tics, hold_bars):
    ind = indicators(df, n_atr, k_exp, n_tics, hold_bars)

    close = df["close"]
    volume = df["volume"]

    cond_expansion = ind["range_norm"] >= k_exp
    cond_tics_bajas = volume < ind["tick_median"]
    cond_cierre_bajo = ind["close_pos"] <= (1.0 / 3.0)

    raw_entries = (cond_expansion & cond_tics_bajas & cond_cierre_bajo).fillna(False)

    sma_close = ind["sma_close"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_vals = raw_entries.values
    close_vals = close.values
    sma_vals = sma_close.values
    n = len(df)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            sma_i = sma_vals[i]
            cond_revert = (not np.isnan(sma_i)) and (close_vals[i] >= sma_i)
            cond_time = bars_in_position >= hold_bars
            if cond_revert or cond_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
            continue

        if entries_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_position = 0

    return entries, exits