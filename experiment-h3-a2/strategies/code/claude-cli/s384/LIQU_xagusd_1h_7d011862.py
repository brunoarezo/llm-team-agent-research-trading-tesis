import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "vol_len": (10, 60, "int"),
    "tick_mult": (1.2, 4.0, "float"),
    "close_pos": (0.4, 0.9, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, lookback, vol_len, tick_mult, close_pos, hold_max):
    eps = 1e-12

    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    # Minimo de las 'lookback' barras PREVIAS a la barra actual (excluida).
    prior_min_low = low.shift(1).rolling(lookback, min_periods=lookback).min()

    # Barrido de stops: el low de la barra actual rompe el minimo previo.
    swept_low = (low < prior_min_low).astype(float)

    # Media de volumen de las 'vol_len' barras previas (excluida la actual).
    avg_vol = volume.shift(1).rolling(vol_len, min_periods=vol_len).mean()
    vol_ratio = volume / (avg_vol + eps)
    vol_spike = (vol_ratio > tick_mult).astype(float)

    # Posicion del cierre dentro del rango de la propia barra.
    bar_range = high - low
    close_position = (close - low) / (bar_range + eps)
    strong_close = (close_position > close_pos).astype(float)

    out = pd.DataFrame(index=df.index)
    out["prior_min_low"] = prior_min_low
    out["swept_low"] = swept_low
    out["avg_vol"] = avg_vol
    out["vol_ratio"] = vol_ratio
    out["vol_spike"] = vol_spike
    out["close_position"] = close_position
    out["strong_close"] = strong_close
    out["signal_bar"] = ((swept_low > 0) & (vol_spike > 0) & (strong_close > 0)).astype(float)

    return out


def generate_signals(df, lookback, vol_len, tick_mult, close_pos, hold_max):
    ind = indicators(df, lookback, vol_len, tick_mult, close_pos, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    n = len(df)

    # La barra de senal es la barra PREVIA ya cerrada: desplazamos una posicion
    # para que la entrada se evalue/ejecute en la barra siguiente, usando
    # solo informacion de la barra anterior ya cerrada.
    signal_bar = ind["signal_bar"].shift(1).fillna(0).astype(bool)
    signal_high = high.shift(1)
    signal_low = low.shift(1)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    target_high = np.nan
    invalid_low = np.nan

    sig_arr = signal_bar.to_numpy()
    sh_arr = signal_high.to_numpy()
    sl_arr = signal_low.to_numpy()
    close_arr = close.to_numpy()

    for i in range(n):
        if not in_position:
            if sig_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                target_high = sh_arr[i]
                invalid_low = sl_arr[i]
        else:
            bars_in_trade += 1
            c = close_arr[i]
            hit_target = (not math.isnan(target_high)) and (c >= target_high)
            hit_invalid = (not math.isnan(invalid_low)) and (c < invalid_low)
            hit_time = bars_in_trade >= hold_max

            if hit_target or hit_invalid or hit_time:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                target_high = np.nan
                invalid_low = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits