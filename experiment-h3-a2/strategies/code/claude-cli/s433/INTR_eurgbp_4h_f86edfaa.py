import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_lookback": (20, 250, "int"),
    "vol_q": (0.10, 0.40, "float"),
    "range_pos": (0.15, 0.45, "float"),
    "atr_mult": (0.8, 2.5, "float"),
    "hold": (1, 5, "int"),
}


def indicators(df, vol_lookback, vol_q, range_pos, atr_mult, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango de la barra (usa solo datos de la propia barra)
    bar_range = (high - low).replace(0, np.nan)

    # Posición de cierre dentro del rango propio de la barra
    close_pos = (close - low) / bar_range

    # Percentil del volumen de tics de la barra respecto a su historia reciente
    # (ventana retrospectiva, sin centrar y sin mirar al futuro)
    vol_rank = volume.rolling(vol_lookback, min_periods=vol_lookback).apply(
        lambda w: (w.iloc[:-1] <= w.iloc[-1]).mean() if len(w) > 1 else np.nan,
        raw=False,
    )

    # ATR clásico (True Range suavizado) calculado solo con datos pasados/actuales
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(vol_lookback, min_periods=vol_lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["close_pos"] = close_pos
    out["vol_rank"] = vol_rank
    out["atr"] = atr
    out["range_vs_atr"] = bar_range / atr.replace(0, np.nan)
    return out


def generate_signals(df, vol_lookback, vol_q, range_pos, atr_mult, hold):
    ind = indicators(df, vol_lookback, vol_q, range_pos, atr_mult, hold)

    low_activity = ind["vol_rank"] <= vol_q
    low_close = ind["close_pos"] < range_pos
    not_extreme = ind["range_vs_atr"] < atr_mult

    valid = ind["vol_rank"].notna() & ind["close_pos"].notna() & ind["range_vs_atr"].notna()

    entries = (low_activity & low_close & not_extreme & valid).fillna(False)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()

    for idx in entry_idx:
        entry_high = high_vals[idx]
        time_exit_idx = idx + hold
        exit_idx = None
        # Busca si el precio cierra por encima del máximo de la barra de entrada
        # antes del límite temporal (sin mirar más allá de lo permitido: se
        # recorre barra a barra hacia adelante, cada una ya cerrada en su turno)
        limit = min(time_exit_idx, n - 1)
        for j in range(idx + 1, limit + 1):
            if close_vals[j] > entry_high:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = time_exit_idx
        if exit_idx <= n - 1:
            exit_arr[exit_idx] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits