import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_mult": (1.2, 3.0, "float"),
    "vol_lookback": (10, 40, "int"),
    "pos_min": (0.5, 0.9, "float"),
    "lookback_close": (5, 20, "int"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, range_mult, vol_lookback, pos_min, lookback_close, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    # media del rango de las 'vol_lookback' barras PREVIAS (shift evita usar la barra actual)
    avg_range = bar_range.rolling(vol_lookback, min_periods=vol_lookback).mean().shift(1)
    range_ratio = bar_range / avg_range

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    close_lag = close.shift(lookback_close)
    close_change = close - close_lag

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["close_lag"] = close_lag
    out["close_change"] = close_change
    return out


def generate_signals(df, range_mult, vol_lookback, pos_min, lookback_close, hold_bars):
    ind = indicators(df, range_mult, vol_lookback, pos_min, lookback_close, hold_bars)

    expanded = ind["range_ratio"] > range_mult
    upper_third = ind["close_pos"] > pos_min
    after_drop = ind["close_change"] < 0

    raw_signal = (
        expanded
        & upper_third
        & after_drop
        & ind["range_ratio"].notna()
        & ind["close_pos"].notna()
        & ind["close_lag"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high_arr = df["high"].values
    close_arr = df["close"].values
    raw_arr = raw_signal.values

    n = len(df)
    in_position = False
    bars_in_pos = 0
    signal_high = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            # salida por tiempo cumplido, o anticipada si el cierre supera el maximo
            # de la barra que origino la senal (uso de datos ya conocidos en la barra i)
            if bars_in_pos >= hold_bars or close_arr[i] > signal_high:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                signal_high = np.nan
            continue

        if raw_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_pos = 0
            signal_high = high_arr[i]

    return entries, exits