import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "vol_mult": (1.2, 3.5, "float"),
    "close_frac": (0.4, 0.8, "float"),
    "atr_mult": (0.8, 2.5, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, lookback, vol_mult, close_frac, atr_mult, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    # Mínimo del rango de 'lookback' barras previas, excluyendo la actual
    prior_min_low = low.shift(1).rolling(window=lookback, min_periods=lookback).min()

    # Volumen promedio de 50 barras (usando datos hasta la barra previa para evitar look-ahead
    # parcial de la barra actual, pero incluimos la actual como "pico" a comparar)
    avg_volume = volume.rolling(window=50, min_periods=50).mean()

    # ATR(14) calculado con datos hasta la barra previa (no incluye la barra actual)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean().shift(1)

    # Posición del cierre dentro del rango de la barra actual
    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    # Rango de la barra actual relativo al ATR previo
    range_vs_atr = (high - low) / atr14

    # Nivel umbral de cierre recuperado
    recovered_level = low + close_frac * (high - low)

    # Máximo de las 2 barras previas (para la salida)
    max_high_prev2 = high.shift(1).rolling(window=2, min_periods=2).max()

    out = pd.DataFrame(index=df.index)
    out["prior_min_low"] = prior_min_low
    out["avg_volume"] = avg_volume
    out["atr14"] = atr14
    out["close_pos_in_range"] = close_pos_in_range
    out["range_vs_atr"] = range_vs_atr
    out["recovered_level"] = recovered_level
    out["max_high_prev2"] = max_high_prev2
    out["volume_ratio"] = volume / avg_volume
    return out


def generate_signals(df, lookback, vol_mult, close_frac, atr_mult, hold_bars):
    ind = indicators(df, lookback, vol_mult, close_frac, atr_mult, hold_bars)

    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    swept_low = low < ind["prior_min_low"]
    volume_spike = volume > vol_mult * ind["avg_volume"]
    closed_strong = close > ind["recovered_level"]
    wide_range = (high - low) > atr_mult * ind["atr14"]

    entries = swept_low & volume_spike & closed_strong & wide_range
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    high_vals = high.values
    low_vals = low.values
    close_vals = close.values

    for idx in entry_idx:
        entry_low = low_vals[idx]
        # Máximo de las 2 barras previas a la entrada (ya calculado, estático desde la entrada)
        target_high = ind["max_high_prev2"].iloc[idx]

        max_bar = min(idx + hold_bars, n - 1)
        exit_found = False
        for j in range(idx + 1, max_bar + 1):
            # Salida por objetivo alcanzado
            if not pd.isna(target_high) and close_vals[j] > target_high:
                exits.iloc[j] = True
                exit_found = True
                break
            # Salida por stop
            if close_vals[j] < entry_low:
                exits.iloc[j] = True
                exit_found = True
                break
        if not exit_found and max_bar > idx:
            exits.iloc[max_bar] = True

    return entries, exits