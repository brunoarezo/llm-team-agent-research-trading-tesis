import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_largo": (50, 300, "int"),
    "pendiente_bars": (5, 40, "int"),
    "pullback_bars": (3, 20, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, ema_largo, pendiente_bars, pullback_bars, hold_max):
    close = df["close"]

    ema = close.ewm(span=ema_largo, adjust=False).mean()

    pendiente = ema.pct_change(pendiente_bars)

    log_ret_pullback = np.log(close / close.shift(pullback_bars))

    out = pd.DataFrame(index=df.index)
    out["ema_largo"] = ema
    out["pendiente"] = pendiente
    out["log_ret_pullback"] = log_ret_pullback
    out["close_vs_ema"] = close - ema

    return out


def generate_signals(df, ema_largo, pendiente_bars, pullback_bars, hold_max):
    ind = indicators(df, ema_largo, pendiente_bars, pullback_bars, hold_max)

    close = df["close"]

    # Todas las magnitudes usadas en la decisión se desplazan una barra:
    # se opera con la última barra cerrada conocida al cierre de la barra actual.
    close_shift = close.shift(1)
    ema_shift = ind["ema_largo"].shift(1)
    pendiente_shift = ind["pendiente"].shift(1)
    log_ret_shift = ind["log_ret_pullback"].shift(1)

    cond_tendencia = close_shift > ema_shift
    cond_pendiente_pos = pendiente_shift > 0
    cond_pullback = log_ret_shift < 0

    entries = cond_tendencia & cond_pendiente_pos & cond_pullback
    entries = entries.fillna(False)

    cond_rotura = close_shift < ema_shift
    cond_pendiente_neg = pendiente_shift < 0

    exits_signal = cond_rotura | cond_pendiente_neg
    exits_signal = exits_signal.fillna(False)

    # Salida adicional por tiempo máximo en posición: se calcula iterando
    # el estado de la posición, usando solo información hasta la barra actual.
    n = len(df)
    exits = exits_signal.copy()
    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    exits_signal_arr = exits_signal.to_numpy()
    exits_arr = exits.to_numpy().copy()

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exits_signal_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
            else:
                exits_arr[i] = False
        else:
            exits_arr[i] = False
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits