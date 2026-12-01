import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_low": (15, 110, "int"),
    "w_rec": (2, 18, "int"),
    "hold": (8, 42, "int"),
    "w_trail": (3, 16, "int"),
}


def indicators(df, w_low, w_rec, hold, w_trail):
    close = df["close"]
    low = df["low"]

    # Minimo de low en la ventana reciente (w_rec barras, excluyendo la actual)
    low_min_recent = low.shift(1).rolling(window=w_rec, min_periods=w_rec).min()

    # Minimo de low en la ventana larga anterior (w_low barras, anterior a la reciente)
    low_min_prior = low.shift(1 + w_rec).rolling(window=w_low, min_periods=w_low).min()

    # Maximo de close en la ventana reciente (w_rec barras, excluyendo la actual)
    close_max_recent = close.shift(1).rolling(window=w_rec, min_periods=w_rec).max()

    # Promedio simple de close en la ventana larga anterior
    close_mean_prior = close.shift(1 + w_rec).rolling(window=w_low, min_periods=w_low).mean()

    # Minimo de close en las w_trail barras inmediatamente anteriores (para el trailing)
    close_min_trail = close.shift(1).rolling(window=w_trail, min_periods=w_trail).min()

    out = pd.DataFrame(index=df.index)
    out["low_min_recent"] = low_min_recent
    out["low_min_prior"] = low_min_prior
    out["close_max_recent"] = close_max_recent
    out["close_mean_prior"] = close_mean_prior
    out["close_min_trail"] = close_min_trail
    out["swept"] = (low_min_recent < low_min_prior).astype(float)
    out["recovered"] = (close > close_max_recent).astype(float)
    out["bullish_context"] = (close > close_mean_prior).astype(float)
    return out


def generate_signals(df, w_low, w_rec, hold, w_trail):
    close = df["close"]
    idx = df.index
    n = len(df)

    ind = indicators(df, w_low, w_rec, hold, w_trail)

    is_midnight = idx.hour == 0 if hasattr(idx, "hour") else pd.Series(False, index=idx)
    if not isinstance(is_midnight, pd.Series):
        is_midnight = pd.Series(is_midnight, index=idx)

    raw_signal = (
        (ind["swept"] == 1.0)
        & (ind["recovered"] == 1.0)
        & (ind["bullish_context"] == 1.0)
        & (~is_midnight)
    )
    raw_signal = raw_signal.fillna(False)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    close_min_trail = ind["close_min_trail"]

    in_position = False
    entry_pos = -1
    pending_exit_signal = False

    close_vals = close.values
    trail_vals = close_min_trail.values
    sig_vals = raw_signal.values
    midnight_vals = is_midnight.values

    for i in range(n):
        if not in_position:
            if sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
                pending_exit_signal = False
        else:
            bars_since_entry = i - entry_pos
            time_exit = bars_since_entry >= hold
            trail_exit = (not np.isnan(trail_vals[i])) and (close_vals[i] < trail_vals[i])
            exit_condition = time_exit or trail_exit

            if pending_exit_signal:
                # Habia una señal de salida pendiente de la barra anterior (medianoche);
                # ejecutar ahora en esta barra (las 04:00).
                exits.iloc[i] = True
                in_position = False
                pending_exit_signal = False
                continue

            if exit_condition:
                if midnight_vals[i]:
                    pending_exit_signal = True
                else:
                    exits.iloc[i] = True
                    in_position = False

    return entries, exits