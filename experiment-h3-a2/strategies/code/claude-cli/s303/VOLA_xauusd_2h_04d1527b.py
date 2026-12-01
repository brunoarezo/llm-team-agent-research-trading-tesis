import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 100, "int"),
    "exp_n": (2, 10, "int"),
    "exp_k": (1.3, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, lookback, exp_n, exp_k, hold_max):
    true_range = _true_range(df)

    median_range = true_range.rolling(lookback, min_periods=lookback).median()
    median_volume = df["volume"].rolling(lookback, min_periods=lookback).median()

    # Máximo rango dentro de las últimas exp_n barras cerradas (incluye la actual)
    max_range_recent = true_range.rolling(exp_n, min_periods=exp_n).max()

    expansion_threshold = median_range * exp_k
    range_expanded = max_range_recent > expansion_threshold

    tick_activity_low = df["volume"] < median_volume

    # Cierre previo a la posible expansión: exp_n barras atrás (barra anterior al bloque de expansión)
    close_before_expansion = df["close"].shift(exp_n)
    close_below_pre_expansion = df["close"] < close_before_expansion

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["median_range"] = median_range
    out["max_range_recent"] = max_range_recent
    out["expansion_threshold"] = expansion_threshold
    out["median_volume"] = median_volume
    out["range_expanded"] = range_expanded.astype(float)
    out["tick_activity_low"] = tick_activity_low.astype(float)
    out["close_before_expansion"] = close_before_expansion
    out["close_below_pre_expansion"] = close_below_pre_expansion.astype(float)

    return out


def generate_signals(df, lookback, exp_n, exp_k, hold_max):
    ind = indicators(df, lookback, exp_n, exp_k, hold_max)

    entries_raw = (
        (ind["range_expanded"] > 0)
        & (ind["tick_activity_low"] > 0)
        & (ind["close_below_pre_expansion"] > 0)
    )
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    entries_raw_vals = entries_raw.values

    in_position = False
    entry_idx = -1
    # Máximo de las exp_n barras previas a la entrada (excluye la barra de entrada misma)
    max_pre_entry = df["high"].rolling(exp_n, min_periods=exp_n).max().shift(1)
    max_pre_entry_vals = max_pre_entry.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            target = max_pre_entry_vals[entry_idx]
            hit_target = (not np.isnan(target)) and (close[i] > target)
            hit_time = bars_held >= hold_max
            if hit_target or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits