import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 80, "int"),           # ventana para el rango verdadero máximo y la mediana de volumen
    "close_pos_threshold": (0.5, 0.9, "float"),  # posición mínima del cierre dentro del rango de la barra (0.75 = cuartil superior)
    "volume_mult": (1.0, 3.0, "float"),    # múltiplo de la mediana de volumen exigido
    "hold_bars": (2, 15, "int"),           # barras de permanencia en la posición tras la entrada
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, lookback, close_pos_threshold, volume_mult, hold_bars):
    true_range = _true_range(df)

    # Máximo del rango verdadero en las últimas `lookback` barras (incluye la barra actual, sin mirar al futuro)
    rolling_max_tr = true_range.rolling(lookback, min_periods=lookback).max()

    # Posición del cierre dentro del rango high-low de la propia barra
    bar_range = df["high"] - df["low"]
    close_position = (df["close"] - df["low"]) / bar_range.replace(0.0, np.nan)

    # Mediana de volumen en las últimas `lookback` barras (incluye la barra actual)
    volume_median = df["volume"].rolling(lookback, min_periods=lookback).median()
    volume_ratio = df["volume"] / volume_median.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "rolling_max_tr": rolling_max_tr,
            "close_position": close_position,
            "volume_ratio": volume_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, close_pos_threshold, volume_mult, hold_bars):
    ind = indicators(df, lookback, close_pos_threshold, volume_mult, hold_bars)

    is_max_range = (ind["true_range"] >= ind["rolling_max_tr"]) & ind["rolling_max_tr"].notna()
    strong_close = ind["close_position"] >= close_pos_threshold
    high_volume = ind["volume_ratio"] >= volume_mult

    entries = (is_max_range & strong_close & high_volume).fillna(False)

    n = len(df)
    positions = np.arange(n)

    # Índice (posición) de la última barra de entrada conocida hasta el momento (solo pasado)
    entry_pos_raw = np.where(entries.values, positions.astype(float), np.nan)
    entry_pos = pd.Series(entry_pos_raw, index=df.index).ffill()

    # Mínimo de la barra de señal de la última entrada conocida hasta el momento (solo pasado)
    entry_low_raw = np.where(entries.values, df["low"].values, np.nan)
    entry_low = pd.Series(entry_low_raw, index=df.index).ffill()

    has_entry = entry_pos.notna()
    bars_since_entry = pd.Series(np.full(n, -1.0), index=df.index)
    bars_since_entry[has_entry] = positions[has_entry.values] - entry_pos[has_entry].values

    exit_time = bars_since_entry == hold_bars
    exit_invalidation = (bars_since_entry > 0) & (df["close"] < entry_low)

    exits = (exit_time | exit_invalidation).fillna(False)

    return entries, exits