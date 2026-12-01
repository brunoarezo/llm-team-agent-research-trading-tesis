import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "pct_low": (0.05, 0.35, "float"),
    "lookback": (30, 250, "int"),
    "hold_max": (5, 60, "int"),
}


def _rolling_percentile_rank(arr):
    # Fraccion de valores de la ventana (incluida la barra actual, que es
    # la ultima del array) que son <= al valor de la barra actual.
    # La ventana es "right-aligned": nunca incluye datos futuros.
    current = arr[-1]
    return np.sum(arr <= current) / arr.size


def indicators(df, atr_n, pct_low, lookback, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True Range clasico, sin usar informacion futura.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_norm = atr / close

    # Media del cierre sobre las mismas atr_n barras: condicion de "no caer
    # en caida libre", materializada en la barra ya cerrada.
    close_sma = close.rolling(window=atr_n, min_periods=atr_n).mean()

    # Percentil trailing del ATR normalizado dentro de las ultimas
    # `lookback` barras (ventana right-aligned, sin lookahead).
    atr_norm_percentile = atr_norm.rolling(
        window=lookback, min_periods=lookback
    ).apply(_rolling_percentile_rank, raw=True)

    # Mediana trailing del ATR normalizado sobre la misma ventana: nivel de
    # "expansion consumada".
    atr_norm_median = atr_norm.rolling(window=lookback, min_periods=lookback).median()

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "atr_norm": atr_norm,
            "close_sma": close_sma,
            "atr_norm_percentile": atr_norm_percentile,
            "atr_norm_median": atr_norm_median,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, pct_low, lookback, hold_max):
    ind = indicators(df, atr_n, pct_low, lookback, hold_max)

    close = df["close"]
    atr_norm = ind["atr_norm"]
    atr_norm_percentile = ind["atr_norm_percentile"]
    atr_norm_median = ind["atr_norm_median"]
    close_sma = ind["close_sma"]

    valid = (
        atr_norm.notna()
        & atr_norm_percentile.notna()
        & atr_norm_median.notna()
        & close_sma.notna()
    )

    # Condicion de entrada: compresion extrema relativa del ATR normalizado
    # (percentil bajo dentro de la ventana) y cierre por encima de su media,
    # ambas evaluadas con datos ya cerrados de la barra actual.
    entry_cond = valid & (atr_norm_percentile < pct_low) & (close > close_sma)

    # Condicion de salida por expansion consumada: el ATR normalizado
    # recupera su mediana trailing.
    expansion_cond = valid & (atr_norm >= atr_norm_median)

    entry_vals = entry_cond.to_numpy()
    expansion_vals = expansion_cond.to_numpy()
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if expansion_vals[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits