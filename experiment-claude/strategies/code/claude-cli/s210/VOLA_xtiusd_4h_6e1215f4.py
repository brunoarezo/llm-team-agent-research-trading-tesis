import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "comp_n": (5, 30, "int"),
    "comp_pct": (0.10, 0.50, "float"),
    "vol_mult": (0.8, 2.5, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, donchian_n, comp_n, comp_pct, vol_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    donchian_n = int(donchian_n)
    comp_n = int(comp_n)
    hold_max = int(hold_max)

    # Canal de Donchian de ruptura (usa solo barras pasadas, excluye la actual)
    donchian_high = high.rolling(donchian_n).max().shift(1)
    exit_n = max(1, donchian_n // 2)
    donchian_low_exit = low.rolling(exit_n).min().shift(1)

    # Rango medio (proxy de volatilidad) de las últimas comp_n barras
    bar_range = (high - low)
    avg_range = bar_range.rolling(comp_n).mean()

    # Percentil de compresión: posición del avg_range actual dentro de su
    # propia distribución de las últimas 250 barras (rank normalizado 0-1)
    lookback = 250
    range_percentile = avg_range.rolling(lookback).rank(pct=True)

    # Se evalúa la compresión en la barra previa a la ruptura (evita futuro)
    range_percentile_prev = range_percentile.shift(1)

    # Actividad de tics: volumen de la barra de ruptura vs media de tics
    # de las últimas comp_n barras (sin incluir la barra actual)
    avg_volume_prior = volume.rolling(comp_n).mean().shift(1)
    volume_ratio = volume / avg_volume_prior

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["avg_range"] = avg_range
    out["range_percentile_prev"] = range_percentile_prev
    out["avg_volume_prior"] = avg_volume_prior
    out["volume_ratio"] = volume_ratio
    return out


def generate_signals(df, donchian_n, comp_n, comp_pct, vol_mult, hold_max):
    ind = indicators(df, donchian_n, comp_n, comp_pct, vol_mult, hold_max)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    was_compressed = ind["range_percentile_prev"] < comp_pct
    activity_confirmed = ind["volume_ratio"] > vol_mult

    entries = breakout & was_compressed & activity_confirmed
    entries = entries.fillna(False)

    exit_signal = close < ind["donchian_low_exit"]
    exit_signal = exit_signal.fillna(False)

    # Stop temporal: cierra la posición tras hold_max barras desde la entrada,
    # calculado sin usar información futura (solo cuenta barras ya transcurridas)
    hold_max = int(hold_max)
    bars_since_entry = pd.Series(np.nan, index=df.index)
    last_entry_idx = None
    time_stop = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    time_stop_arr = np.zeros(n, dtype=bool)
    for pos in entry_positions:
        stop_pos = pos + hold_max
        if stop_pos < n:
            time_stop_arr[stop_pos] = True
    time_stop = pd.Series(time_stop_arr, index=df.index)

    exits = exit_signal | time_stop

    return entries, exits