import pandas as pd
import numpy as np

PARAM_SPACE = {
    "L": (10, 80, "int"),
    "F": (0.5, 1.5, "float"),
    "R": (0.5, 1.5, "float"),
    "H": (3, 30, "int"),
}


def indicators(df, L, F, R, H):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rng = high - low

    # Volumen medio de las L barras previas (sin incluir la barra actual)
    vol_avg = volume.rolling(window=L, min_periods=L).mean().shift(1)
    vol_ratio = volume / vol_avg

    # Razón entre el rango de la barra actual y el de la barra previa
    range_ratio = rng / rng.shift(1)

    # Racha bajista de dos cierres consecutivos: close[t] < close[t-1] y close[t-1] < close[t-2]
    down1 = (close < close.shift(1)).astype(float)
    down_streak2 = down1 * down1.shift(1)

    # Señal (evaluada con datos ya cerrados de la barra t)
    signal_raw = (
        (down_streak2 == 1.0)
        & (volume < F * vol_avg)
        & (rng < R * rng.shift(1))
    )

    # Nivel objetivo de salida: máximo de las dos barras de la secuencia (t-1 y t)
    two_bar_high = pd.concat([high, high.shift(1)], axis=1).max(axis=1)
    target_raw = two_bar_high.where(signal_raw)

    # El objetivo se conoce recién en la barra de entrada (t+1), de forma causal
    target_at_entry = target_raw.shift(1)
    entries_raw = signal_raw.shift(1).fillna(False).astype(bool)
    target_level = target_at_entry.where(entries_raw).ffill()

    # Barras transcurridas desde la última entrada (causal, vía ffill de índices pasados)
    idx_arr = np.arange(len(df), dtype=float)
    entry_idx = pd.Series(np.where(entries_raw, idx_arr, np.nan), index=df.index).ffill()
    bars_since_entry = pd.Series(idx_arr, index=df.index) - entry_idx

    out = pd.DataFrame(
        {
            "vol_avg": vol_avg,
            "vol_ratio": vol_ratio,
            "range_ratio": range_ratio,
            "down_streak2": down_streak2,
            "target_level": target_level,
            "bars_since_entry": bars_since_entry,
        },
        index=df.index,
    )
    return out


def generate_signals(df, L, F, R, H):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rng = high - low

    vol_avg = volume.rolling(window=L, min_periods=L).mean().shift(1)

    down1 = (close < close.shift(1)).astype(float)
    down_streak2 = down1 * down1.shift(1)

    signal_raw = (
        (down_streak2 == 1.0)
        & (volume < F * vol_avg)
        & (rng < R * rng.shift(1))
    )
    signal_raw = signal_raw.fillna(False)

    # Entrada en la apertura de la barra siguiente al disparo de la señal
    entries = signal_raw.shift(1)
    entries = entries.fillna(False).astype(bool)

    # Nivel objetivo de salida: máximo de las dos barras que generaron la señal
    two_bar_high = pd.concat([high, high.shift(1)], axis=1).max(axis=1)
    target_raw = two_bar_high.where(signal_raw)
    target_at_entry = target_raw.shift(1)
    target_level = target_at_entry.where(entries).ffill()

    idx_arr = np.arange(len(df), dtype=float)
    entry_idx = pd.Series(np.where(entries, idx_arr, np.nan), index=df.index).ffill()
    bars_since_entry = pd.Series(idx_arr, index=df.index) - entry_idx

    exit_by_target = close > target_level
    exit_by_time = bars_since_entry >= H

    exits = exit_by_target | exit_by_time
    exits = exits.fillna(False).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits