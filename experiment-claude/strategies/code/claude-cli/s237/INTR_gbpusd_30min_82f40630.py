import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (10, 80, "int"),
    "vol_percentile": (0.60, 0.95, "float"),
    "range_percentile": (0.30, 0.70, "float"),
    "close_pos_thresh": (0.55, 0.90, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, n_lookback, vol_percentile, range_percentile, close_pos_thresh, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low

    # Umbral de volumen: percentil rolling calculado solo con datos pasados
    vol_threshold = volume.rolling(n_lookback, min_periods=n_lookback).quantile(vol_percentile)

    # Mediana rolling del rango (percentil configurable) calculada solo con datos pasados
    range_threshold = bar_range.rolling(n_lookback, min_periods=n_lookback).quantile(range_percentile)

    # Posición del cierre dentro del rango de la barra (0 = low, 1 = high)
    close_position = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["volume"] = volume
    out["vol_threshold"] = vol_threshold
    out["range_threshold"] = range_threshold
    out["close_position"] = close_position
    out["is_high_volume"] = volume > vol_threshold
    out["is_compressed_range"] = bar_range < range_threshold
    out["is_top_close"] = close_position > close_pos_thresh
    return out


def generate_signals(df, n_lookback, vol_percentile, range_percentile, close_pos_thresh, hold_bars):
    ind = indicators(df, n_lookback, vol_percentile, range_percentile, close_pos_thresh, hold_bars)

    signal_bar = (
        ind["is_high_volume"]
        & ind["is_compressed_range"]
        & ind["is_top_close"]
    ).fillna(False)

    # Entrada en la apertura de la barra siguiente al cierre de la barra señal
    entries = signal_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    low = df["low"]
    close = df["close"]

    signal_low = low.where(signal_bar)
    # Nivel de stop vigente para cada barra: el low de la última barra señal
    # activa (arrastrado hacia adelante), sin usar información futura.
    active_stop_level = signal_low.shift(1).ffill()

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        stop_level = active_stop_level.iloc[pos]
        exit_pos = min(pos + hold_bars, n - 1)

        # Buscar si el precio de cierre rompe el stop antes de cumplir hold_bars
        stop_hit_pos = None
        end_scan = min(pos + hold_bars, n - 1)
        for j in range(pos, end_scan + 1):
            if pd.notna(stop_level) and close.iloc[j] < stop_level:
                stop_hit_pos = j
                break

        final_exit_pos = stop_hit_pos if stop_hit_pos is not None else exit_pos
        exits.iloc[final_exit_pos] = True

    return entries.astype(bool), exits.astype(bool)