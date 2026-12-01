import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_bars": (4, 16, "int"),
    "trend_window": (40, 200, "int"),
    "k_std": (0.5, 2.5, "float"),
    "hold_bars": (10, 60, "int"),
    "friday_offset": (0, 8, "int"),
}


def _session_stats(df, lookback_bars, trend_window):
    close = df["close"]

    # Retorno acumulado de las N barras previas ya cerradas (sin incluir la actual)
    ret_block = close.shift(1) / close.shift(1 + lookback_bars) - 1.0

    # Desviacion tipica de esos retornos sobre ventana larga ya cerrada
    ret_block_std = ret_block.rolling(trend_window, min_periods=trend_window).std()
    ret_block_std = ret_block_std.shift(1)

    # Mediana del rango (high-low) de las N barras previas ya cerradas
    high_block = df["high"].shift(1).rolling(lookback_bars, min_periods=lookback_bars).max()
    low_block = df["low"].shift(1).rolling(lookback_bars, min_periods=lookback_bars).min()
    median_range = (high_block + low_block) / 2.0

    return ret_block, ret_block_std, median_range


def indicators(df, lookback_bars, trend_window, k_std, hold_bars, friday_offset):
    ret_block, ret_block_std, median_range = _session_stats(df, lookback_bars, trend_window)

    idx = df.index
    is_friday = pd.Series(idx.dayofweek == 4, index=idx)

    # posicion de la barra dentro del dia (orden ascendente de barras dentro de cada fecha)
    day_key = pd.Series(idx.date, index=idx)
    bar_pos_in_day = pd.Series(np.arange(len(idx)), index=idx).groupby(day_key).rank(method="first") - 1
    bars_per_day = bar_pos_in_day.groupby(day_key).transform("max") + 1
    target_pos = (bars_per_day - 1 - friday_offset).clip(lower=0)
    is_target_bar = is_friday & (bar_pos_in_day == target_pos)

    threshold = -k_std * ret_block_std

    out = pd.DataFrame(index=idx)
    out["ret_block"] = ret_block
    out["ret_block_std"] = ret_block_std
    out["threshold"] = threshold
    out["median_range"] = median_range
    out["is_target_bar"] = is_target_bar.astype(float)
    out["close"] = close_ref = df["close"]
    return out


def generate_signals(df, lookback_bars, trend_window, k_std, hold_bars, friday_offset):
    ind = indicators(df, lookback_bars, trend_window, k_std, hold_bars, friday_offset)

    valid = ind["ret_block"].notna() & ind["ret_block_std"].notna() & ind["median_range"].notna()
    weak_friday = (ind["ret_block"] < ind["threshold"]) & valid
    entries = (ind["is_target_bar"] > 0.5) & weak_friday
    entries = entries.fillna(False)

    close = df["close"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    median_vals = ind["median_range"].to_numpy()
    close_vals = close.to_numpy()

    for pos in entry_positions:
        time_exit_pos = pos + hold_bars
        rec_level = median_vals[pos]
        exit_pos = None
        end_scan = min(time_exit_pos, n - 1)
        for j in range(pos + 1, end_scan + 1):
            if not math.isnan(rec_level) and close_vals[j] >= rec_level:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = min(time_exit_pos, n - 1)
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits