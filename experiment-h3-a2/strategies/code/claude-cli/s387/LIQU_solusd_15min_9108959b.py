import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_lookback": (5, 40, "int"),
    "close_pos_thresh": (0.5, 0.85, "float"),
    "tick_mult": (0.8, 2.5, "float"),
    "vol_median_win": (20, 80, "int"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, k_lookback, close_pos_thresh, tick_mult, vol_median_win, hold_bars):
    eps = 1e-12

    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    # Mínimo de las K barras previas (sin incluir la actual)
    min_low_prev_k = low.shift(1).rolling(window=k_lookback, min_periods=k_lookback).min()

    # Máximo de las K barras previas (sin incluir la actual) - usado en salida
    max_high_prev_k = high.shift(1).rolling(window=k_lookback, min_periods=k_lookback).max()

    # Posición del cierre dentro del rango de la barra
    bar_range = (high - low)
    close_pos = (close - low) / (bar_range + eps)

    # Mediana de volumen de las últimas vol_median_win barras previas (sin incluir la actual)
    vol_median_prev = volume.shift(1).rolling(window=vol_median_win, min_periods=vol_median_win).median()

    out = pd.DataFrame(index=df.index)
    out["min_low_prev_k"] = min_low_prev_k
    out["max_high_prev_k"] = max_high_prev_k
    out["close_pos"] = close_pos
    out["vol_median_prev"] = vol_median_prev
    out["vol_ratio"] = volume / (vol_median_prev + eps)
    out["swept_low"] = (low < min_low_prev_k).astype(float)

    return out


def generate_signals(df, k_lookback, close_pos_thresh, tick_mult, vol_median_win, hold_bars):
    eps = 1e-12
    ind = indicators(df, k_lookback, close_pos_thresh, tick_mult, vol_median_win, hold_bars)

    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    swept_low = low < ind["min_low_prev_k"]
    strong_close = ind["close_pos"] > close_pos_thresh
    volume_expand = volume > (ind["vol_median_prev"] * tick_mult)

    signal_bar = (swept_low & strong_close & volume_expand).fillna(False)

    # La entrada se dispara en la barra SIGUIENTE a la señal (abrir t+1),
    # sin mirar nada de la barra en curso.
    entries = signal_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    # Nivel de referencia para la salida (a): máximo de las K barras previas
    # a la entrada, es decir, el mismo valor calculado en la barra de señal.
    target_level = ind["max_high_prev_k"].shift(1)
    # Stop estructural (c): low de la barra señal.
    stop_level = low.shift(1)

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        target = target_level.iloc[i]
        stop = stop_level.iloc[i]
        if pd.isna(target) or pd.isna(stop):
            continue
        last_bar = min(i + hold_bars, n - 1)
        exit_set = False
        for j in range(i + 1, last_bar + 1):
            c = close.iloc[j]
            if c > target or c < stop:
                exits.iloc[j] = True
                exit_set = True
                break
        if not exit_set:
            exits.iloc[last_bar] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits