import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "close_pos": (0.5, 0.9, "float"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, lookback, range_mult, close_pos, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    bar_range = high - low

    # Mínimo y máximo de las 'lookback' barras anteriores a la actual
    # (shift(1) para no incluir la barra en curso, sin datos futuros).
    rolling_low_prev = low.shift(1).rolling(window=lookback, min_periods=lookback).min()
    rolling_high_prev = high.shift(1).rolling(window=lookback, min_periods=lookback).max()

    # Mediana del rango de las últimas 20 barras, incluyendo la actual
    median_range_20 = bar_range.rolling(window=20, min_periods=20).median()

    # Posición del cierre dentro del rango de la barra
    close_position = (close - low) / bar_range.replace(0, np.nan)

    breaks_low = (low <= rolling_low_prev).astype(float)
    range_ratio = bar_range / median_range_20.replace(0, np.nan)
    wide_range = (range_ratio > range_mult).astype(float)
    strong_close = (close_position > close_pos).astype(float)

    out = pd.DataFrame(index=df.index)
    out["rolling_low_prev"] = rolling_low_prev
    out["rolling_high_prev"] = rolling_high_prev
    out["bar_range"] = bar_range
    out["median_range_20"] = median_range_20
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["breaks_low"] = breaks_low
    out["wide_range"] = wide_range
    out["strong_close"] = strong_close

    return out


def generate_signals(df, lookback, range_mult, close_pos, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    ind = indicators(df, lookback, range_mult, close_pos, hold_bars)

    low_broken = low <= ind["rolling_low_prev"]
    wide_enough = ind["range_ratio"] > range_mult
    close_strong = ind["close_position"] > close_pos

    valid = ind["rolling_low_prev"].notna() & ind["median_range_20"].notna() & (ind["bar_range"] > 0)

    entries = low_broken & wide_enough & close_strong & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    close_vals = close.values
    high_target_vals = ind["rolling_high_prev"].values

    for i in entry_idx:
        target_exit = min(i + hold_bars, n - 1)
        target_level = high_target_vals[i]

        exit_pos = target_exit  # por defecto: salida temporal al final del hold

        if not np.isnan(target_level):
            # Buscar la primera barra posterior a la entrada cuyo cierre
            # supere el máximo previo (reversión completa), dentro del hold.
            for j in range(i + 1, target_exit + 1):
                if close_vals[j] > target_level:
                    exit_pos = j
                    break

        exits.iloc[exit_pos] = True

    return entries, exits