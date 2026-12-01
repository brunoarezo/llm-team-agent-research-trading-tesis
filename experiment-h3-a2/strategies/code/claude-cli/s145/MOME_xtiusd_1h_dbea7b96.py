import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_v": (5, 30, "int"),
    "mult_v": (1.1, 3.0, "float"),
    "umbral_pos": (0.5, 0.9, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n_v, mult_v, umbral_pos, hold_bars):
    volume = df["volume"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Volumen medio de las n_v barras PREVIAS (excluye la barra actual para
    # que la propia barra de expansion no infle su propio umbral).
    avg_volume = volume.shift(1).rolling(window=n_v, min_periods=n_v).mean()

    # Ratio de expansion de actividad respecto a la media historica reciente.
    vol_ratio = volume / avg_volume.replace(0, np.nan)

    # Posicion del cierre dentro del rango de la barra (0 = minimo, 1 = maximo).
    rng = (high - low)
    pos_in_range = pd.Series(
        np.where(rng.values > 0, (close.values - low.values) / np.where(rng.values > 0, rng.values, 1.0), np.nan),
        index=df.index,
    )

    close_prev = close.shift(1)
    momentum_up = (close > close_prev).astype(float)

    raw_entry = (
        (vol_ratio > mult_v)
        & (pos_in_range > umbral_pos)
        & (momentum_up > 0)
    ).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["avg_volume"] = avg_volume
    out["vol_ratio"] = vol_ratio
    out["pos_in_range"] = pos_in_range
    out["close_prev"] = close_prev
    out["momentum_up"] = momentum_up
    out["raw_entry"] = raw_entry.astype(float)
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, n_v, mult_v, umbral_pos, hold_bars):
    ind = indicators(df, n_v, mult_v, umbral_pos, hold_bars)
    raw_entry = ind["raw_entry"].astype(bool).values

    low_vals = df["low"].values
    close_vals = df["close"].values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    entry_low = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                entry_low = low_vals[i]
        else:
            bars_in_trade += 1
            invalidated = close_vals[i] < entry_low
            time_out = bars_in_trade >= hold_bars
            if invalidated or time_out:
                exits[i] = True
                in_position = False
                entry_low = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits