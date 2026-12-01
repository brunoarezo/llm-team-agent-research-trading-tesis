import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_level": (6, 18, "int"),
    "depth_atr": (0.2, 0.7, "float"),
    "target_atr": (0.75, 2.0, "float"),
    "hold_max": (3, 12, "int"),
}


def indicators(df, w_level, depth_atr, target_atr, hold_max):
    low = df["low"]
    high = df["high"]

    # Nivel: minimo de low sobre las w_level barras previas (excluye la actual)
    level = low.shift(1).rolling(window=w_level, min_periods=w_level).min()

    # Escala: media de (high-low) sobre esas mismas w_level barras previas
    bar_range = high - low
    scale = bar_range.shift(1).rolling(window=w_level, min_periods=w_level).mean()

    # Umbral de perforacion
    threshold = level - depth_atr * scale

    out = pd.DataFrame(index=df.index)
    out["level"] = level
    out["scale"] = scale
    out["threshold"] = threshold
    out["low"] = low
    return out


def generate_signals(df, w_level, depth_atr, target_atr, hold_max):
    ind = indicators(df, w_level, depth_atr, target_atr, hold_max)

    n = len(df)
    index = df.index
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()
    scale_arr = ind["scale"].to_numpy()
    level_arr = ind["level"].to_numpy()
    threshold_arr = ind["threshold"].to_numpy()

    valid_scale = ~np.isnan(scale_arr) & (scale_arr > 0)
    valid_level = ~np.isnan(level_arr)

    raw_signal = (
        valid_scale
        & valid_level
        & (low_arr <= threshold_arr)
    )

    # Identificar barras no operables (00:00)
    try:
        hours = index.hour
        is_midnight = (hours == 0)
    except AttributeError:
        is_midnight = np.zeros(n, dtype=bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_scale = 0.0
    bars_held = 0
    pending_entry_idx = -1  # senal detectada, esperando barra operable
    pending_exit_reason = None  # salida detectada, esperando barra operable

    for t in range(n):
        # Primero: si hay una salida pendiente (trasladada de 00:00), ejecutar
        # en esta barra si ya es operable.
        if pending_exit_reason is not None:
            if not is_midnight[t]:
                exits[t] = True
                in_position = False
                pending_exit_reason = None
                entry_price = 0.0
                entry_scale = 0.0
                bars_held = 0
            else:
                # sigue sin ser operable, seguir esperando
                pass
            continue

        # Si hay una entrada pendiente (trasladada de 00:00), ejecutar aqui
        if pending_entry_idx != -1:
            if not is_midnight[t]:
                entries[t] = True
                in_position = True
                entry_price = close_arr[t]
                entry_scale = scale_arr[pending_entry_idx]
                bars_held = 0
                pending_entry_idx = -1
            continue

        if in_position:
            bars_held += 1
            hit_target = close_arr[t] >= entry_price + target_atr * entry_scale
            hit_stop = close_arr[t] <= entry_price - 2.0 * entry_scale
            hit_hold = bars_held >= hold_max

            if hit_target or hit_stop or hit_hold:
                if not is_midnight[t]:
                    exits[t] = True
                    in_position = False
                    entry_price = 0.0
                    entry_scale = 0.0
                    bars_held = 0
                else:
                    pending_exit_reason = "target" if hit_target else ("stop" if hit_stop else "hold")
            continue

        # No hay posicion abierta: evaluar nueva senal
        if raw_signal[t]:
            if not is_midnight[t]:
                entries[t] = True
                in_position = True
                entry_price = close_arr[t]
                entry_scale = scale_arr[t]
                bars_held = 0
            else:
                pending_entry_idx = t

    entries = pd.Series(entries, index=index)
    exits = pd.Series(exits, index=index)
    return entries, exits