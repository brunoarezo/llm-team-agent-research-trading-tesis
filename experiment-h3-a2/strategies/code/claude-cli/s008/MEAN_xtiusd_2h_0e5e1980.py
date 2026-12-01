import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (20, 80, "int"),
    "expansion_mult": (1.1, 2.5, "float"),
    "close_rank_period": (10, 40, "int"),
    "exit_lookback": (5, 20, "int"),
    "max_bars_held": (8, 30, "int"),
    "stop_atr_mult": (0.6, 2.2, "float"),
}


def indicators(df, atr_period, expansion_mult, close_rank_period, exit_lookback,
                max_bars_held, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True range y ATR (usando solo barras cerradas anteriores)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)  # ATR de barras cerradas ANTERIORES a la actual

    # Posición del cierre dentro del rango de su propia barra (0 = mínimo, 1 = máximo)
    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    # Rango verdadero de la barra actual y de la anterior, promediado
    tr_avg_2 = (tr + tr.shift(1)) / 2.0

    # Condición de expansión: TR medio de las dos últimas barras vs ATR previo
    expansion_ratio = tr_avg_2 / atr_prev

    # Cierre mínimo de las últimas N barras (incluye la actual, todas cerradas)
    rolling_min_close = close.rolling(close_rank_period, min_periods=close_rank_period).min()

    # Máximo de cierre de las N barras previas a la actual (para la salida por objetivo)
    max_close_prev_n = close.shift(1).rolling(exit_lookback, min_periods=exit_lookback).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["close_pos_in_range"] = close_pos_in_range
    out["tr_avg_2"] = tr_avg_2
    out["expansion_ratio"] = expansion_ratio
    out["rolling_min_close"] = rolling_min_close
    out["max_close_prev_n"] = max_close_prev_n
    return out


def generate_signals(df, atr_period, expansion_mult, close_rank_period, exit_lookback,
                      max_bars_held, stop_atr_mult):
    ind = indicators(df, atr_period, expansion_mult, close_rank_period, exit_lookback,
                      max_bars_held, stop_atr_mult)

    close = df["close"]
    low = df["low"]

    close_pos = ind["close_pos_in_range"]
    lower_third_now = close_pos <= (1.0 / 3.0)
    lower_third_prev = close_pos.shift(1) <= (1.0 / 3.0)

    expansion_ok = ind["expansion_ratio"] > expansion_mult

    is_lowest_close = close <= ind["rolling_min_close"]

    entries = (
        lower_third_now
        & lower_third_prev
        & expansion_ok
        & is_lowest_close
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    atr_prev_arr = ind["atr_prev"].to_numpy()
    max_close_prev_n_arr = ind["max_close_prev_n"].to_numpy()

    for i in entry_idx:
        entry_low = low_arr[i]
        atr_at_entry = atr_prev_arr[i]
        if np.isnan(atr_at_entry):
            continue
        stop_level = entry_low - stop_atr_mult * atr_at_entry
        target_level = max_close_prev_n_arr[i]

        end = min(i + max_bars_held, n - 1)
        exit_j = end  # salida por tiempo por defecto (límite de barras)
        for j in range(i + 1, end + 1):
            if not np.isnan(target_level) and close_arr[j] > target_level:
                exit_j = j
                break
            if close_arr[j] < stop_level:
                exit_j = j
                break
        exits.iloc[exit_j] = True

    return entries, exits