import pandas as pd
import numpy as np

PARAM_SPACE = {
    "window": (6, 12, "int"),
    "L_rec": (12, 20, "int"),
    "floor_bars": (10, 20, "int"),
    "hold_max": (8, 12, "int"),
}


def indicators(df, window, L_rec, floor_bars, hold_max):
    high = df["high"]
    low = df["low"]

    up_move = (high - high.shift(1)).clip(lower=0)
    range_bar = (high - low)

    sum_up = up_move.rolling(window=window, min_periods=window).sum()
    sum_range = range_bar.rolling(window=window, min_periods=window).sum()

    x = pd.Series(np.nan, index=df.index)
    valid = sum_range > 0
    x[valid] = sum_up[valid] / sum_range[valid]
    x = x.clip(lower=0.0, upper=1.0)

    # record sobre las L_rec barras PREVIAS a la actual (no incluye la actual)
    prior_max = x.shift(1).rolling(window=L_rec, min_periods=L_rec).max()

    is_record = x >= prior_max

    floor_level = low.shift(1).rolling(window=floor_bars, min_periods=floor_bars).min()

    out = pd.DataFrame(index=df.index)
    out["x"] = x
    out["prior_max"] = prior_max
    out["is_record"] = is_record.astype(float)
    out["floor_level"] = floor_level
    return out


def generate_signals(df, window, L_rec, floor_bars, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, window, L_rec, floor_bars, hold_max)
    is_record = ind["is_record"].fillna(False).astype(bool)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    idx = df.index
    in_position = False
    entry_floor = None
    bars_in_pos = 0

    # señal en t -> ejecución en apertura de t+1 (siguiente barra)
    signal_pending = False

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            exit_now = False

            # salida por suelo: cierre actual por debajo del suelo fijo
            if entry_floor is not None and not np.isnan(entry_floor):
                if close.iloc[i] < entry_floor:
                    exit_now = True

            # salida por tope de tenencia
            if bars_in_pos >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_floor = None
                bars_in_pos = 0
            # consumir señal pendiente si estaba programada para hoy
            if signal_pending:
                signal_pending = False

        else:
            if signal_pending:
                signal_pending = False
                # evaluar entrada en la apertura de esta barra
                floor_val = ind["floor_level"].iloc[i]
                if not np.isnan(floor_val):
                    # si la condicion de salida ya se cumple al entrar, se cancela
                    cancel = close.iloc[i] < floor_val
                    if not cancel:
                        entries.iloc[i] = True
                        in_position = True
                        entry_floor = floor_val
                        bars_in_pos = 0

            # programar nueva señal si hoy hay record y no hay posición
            if not in_position and is_record.iloc[i]:
                signal_pending = True

    return entries, exits