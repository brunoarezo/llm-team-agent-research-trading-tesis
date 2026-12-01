import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.2, 3.5, "float"),
    "close_pos_max": (0.15, 0.45, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, atr_mult, close_pos_max, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    bar_return = close - prev_close

    is_capitulation = (
        (true_range > atr_mult * atr)
        & (close_position <= close_pos_max)
        & (bar_return < 0)
    )

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["close_position"] = close_position
    out["bar_return"] = bar_return
    out["is_capitulation"] = is_capitulation
    out["capitulation_low"] = low.where(is_capitulation)
    out["capitulation_high"] = high.where(is_capitulation)

    return out


def generate_signals(df, atr_n, atr_mult, close_pos_max, hold_max):
    ind = indicators(df, atr_n, atr_mult, close_pos_max, hold_max)

    is_capitulation = ind["is_capitulation"]
    low = df["low"]
    high = df["high"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Estado de la barra de capitulación pendiente de confirmación (para
    # decidir la entrada en la barra siguiente ya cerrada).
    pending_cap_low = None
    pending_cap_high = None

    # Estado de posición abierta.
    in_position = False
    target_high = None
    bars_in_trade = 0

    cap_prev = is_capitulation.values
    low_v = low.values
    high_v = high.values
    close_v = close.values

    for i in range(n):
        # Gestión de salida si hay posición abierta (evaluada con la barra
        # actual ya cerrada).
        if in_position:
            bars_in_trade += 1
            if close_v[i] > target_high or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                target_high = None
                bars_in_trade = 0

        # Confirmar entrada usando la barra de capitulación detectada en la
        # barra anterior (i-1) y la barra actual (i) ya cerrada.
        if not in_position and pending_cap_low is not None:
            if low_v[i] >= pending_cap_low:
                entries.iloc[i] = True
                in_position = True
                target_high = pending_cap_high
                bars_in_trade = 0
            pending_cap_low = None
            pending_cap_high = None

        # Registrar si la barra actual (ya cerrada) es una capitulación,
        # para confirmar en la siguiente iteración.
        if cap_prev[i]:
            pending_cap_low = low_v[i]
            pending_cap_high = high_v[i]

    return entries, exits