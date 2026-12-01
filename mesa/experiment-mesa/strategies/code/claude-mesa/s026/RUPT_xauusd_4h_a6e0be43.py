import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (6, 20, "int"),
    "pre_max": (1.0, 3.5, "float"),
    "buf": (0.0, 0.1, "float"),
    "hold": (2, 6, "int"),
}


def indicators(df, n, pre_max, buf, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()
    atr_prev = atr.shift(1)

    # level: max de los n cierres/máximos previos, sin incluir la barra actual
    level = high.shift(1).rolling(n, min_periods=n).max()

    pre = (close.shift(1) - close.shift(13)) / atr_prev

    breakout_thresh = level + buf * atr_prev

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["level"] = level
    out["pre"] = pre
    out["breakout_thresh"] = breakout_thresh
    out["close"] = close
    return out


def generate_signals(df, n, pre_max, buf, hold):
    ind = indicators(df, n, pre_max, buf, hold)
    n_bars = len(df)

    level = ind["level"]
    close = ind["close"]
    thresh = ind["breakout_thresh"]
    pre = ind["pre"]

    # Hora del broker a partir del índice de tiempo
    try:
        hour = pd.Series(df.index.hour, index=df.index)
    except AttributeError:
        hour = pd.Series(0, index=df.index)

    # Condición base de ruptura sobre la barra cerrada t
    raw_signal = (
        close.notna()
        & level.notna()
        & thresh.notna()
        & pre.notna()
        & (close > thresh)
        & (pre <= pre_max)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    entry_level = None
    bars_held = 0
    pending_entry = False  # señal postergada por hora no operable

    raw_vals = raw_signal.values
    hour_vals = hour.values
    close_vals = close.values
    level_vals = level.values

    for t in range(n_bars - 1):
        # Si hay una entrada pendiente de postergación, intentar ejecutarla
        if pending_entry and not in_position:
            if hour_vals[t] != 0:
                entries.iloc[t] = True
                in_position = True
                entry_idx = t
                entry_level = pending_entry_level
                bars_held = 0
                pending_entry = False
            # si sigue siendo hora 00:00, se mantiene postergada una barra mas

        # Evaluar señal nueva en t (barra cerrada), para operar en t+1 (o postergar)
        if raw_vals[t] and not in_position and not pending_entry:
            next_idx = t + 1
            if hour_vals[next_idx] != 0:
                entries.iloc[next_idx] = True
                in_position = True
                entry_idx = next_idx
                entry_level = level_vals[t]
                bars_held = 0
            else:
                pending_entry = True
                pending_entry_level = level_vals[t]

        # Gestionar salida si hay posición abierta y ya se ejecutó la entrada
        if in_position and entry_idx is not None and t >= entry_idx:
            bars_held = t - entry_idx
            failed_breakout = close_vals[t] < entry_level
            time_stop = bars_held >= hold
            if failed_breakout or time_stop:
                exit_bar = t + 1
                if exit_bar < n_bars:
                    # posponer salida si cae en hora 00:00
                    while exit_bar < n_bars and hour_vals[exit_bar] == 0:
                        exit_bar += 1
                    if exit_bar < n_bars:
                        exits.iloc[exit_bar] = True
                in_position = False
                entry_idx = None
                entry_level = None
                bars_held = 0

    return entries, exits