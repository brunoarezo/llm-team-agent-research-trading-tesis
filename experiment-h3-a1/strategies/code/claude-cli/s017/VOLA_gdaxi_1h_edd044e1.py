import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (10, 40, "int"),
    "retardo": (2, 20, "int"),
    "ratio": (0.3, 0.9, "float"),
    "hold_bars": (3, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _offset_of_max(window):
    # posición (barras atrás desde el final de la ventana) donde ocurrió el máximo
    return (len(window) - 1) - np.argmax(window)


def indicators(df, lookback, retardo, ratio, hold_bars):
    true_range = _true_range(df)

    # máximo del true range dentro de la ventana [t-lookback+1, t] (incluye la barra actual)
    roll_max_tr = true_range.rolling(window=lookback, min_periods=lookback).max()

    # a cuántas barras atrás (0 = barra actual) ocurrió ese máximo dentro de la ventana
    argmax_offset = true_range.rolling(window=lookback, min_periods=lookback).apply(
        _offset_of_max, raw=True
    )

    # cociente entre el rango actual y el pico detectado en la ventana (contracción)
    ratio_to_peak = true_range / roll_max_tr

    # máximo del true range de las `lookback` barras estrictamente anteriores a la actual
    regime_max_prior = true_range.shift(1).rolling(window=lookback, min_periods=lookback).max()

    # >1 significa que la barra actual reexpande el rango por encima del régimen previo
    reexpansion_ratio = true_range / regime_max_prior

    body = df["close"] - df["open"]

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "roll_max_tr": roll_max_tr,
            "argmax_offset": argmax_offset,
            "ratio_to_peak": ratio_to_peak,
            "regime_max_prior": regime_max_prior,
            "reexpansion_ratio": reexpansion_ratio,
            "body": body,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, retardo, ratio, hold_bars):
    ind = indicators(df, lookback, retardo, ratio, hold_bars)

    peak_delayed = (ind["argmax_offset"] >= 2) & (ind["argmax_offset"] <= retardo)
    contracted = ind["ratio_to_peak"] < ratio
    bullish = ind["body"] > 0

    entry_raw = (peak_delayed & contracted & bullish).fillna(False)
    reexpansion = (ind["reexpansion_ratio"] > 1.0).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_i = -1

    entry_raw_vals = entry_raw.to_numpy()
    reexpansion_vals = reexpansion.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_raw_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_i = i
        else:
            bars_since_entry = i - entry_i
            if bars_since_entry >= 1 and (
                reexpansion_vals[i] or bars_since_entry >= hold_bars
            ):
                exits.iat[i] = True
                in_position = False

    return entries, exits