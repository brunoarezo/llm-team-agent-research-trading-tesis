import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (8, 30, "int"),
    "inval_f": (0.1, 0.6, "float"),
    "hold": (6, 36, "int"),
}


def indicators(df, k, inval_f, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    log_close = np.log(close)

    window = 2 * k

    # Retorno log neto de cada uno de los dos bloques disjuntos de k barras
    # que terminan en la barra de decision t.
    block2_ret = log_close - log_close.shift(k)          # bloque reciente: t-k+1..t
    block1_ret = log_close.shift(k) - log_close.shift(window)  # bloque anterior: t-2k+1..t-k

    # Maximo de cierres de toda la ventana de formacion (2k barras) terminada en t
    roll_max_close = close.rolling(window=window, min_periods=window).max()

    # Rango de la ventana de formacion, congelado en t
    roll_high_max = high.rolling(window=window, min_periods=window).max()
    roll_low_min = low.rolling(window=window, min_periods=window).min()
    R = roll_high_max - roll_low_min

    out = pd.DataFrame(index=df.index)
    out["block1_ret"] = block1_ret
    out["block2_ret"] = block2_ret
    out["roll_max_close"] = roll_max_close
    out["R"] = R
    return out


def generate_signals(df, k, inval_f, hold):
    close = df["close"]
    ind = indicators(df, k, inval_f, hold)

    block1_ret = ind["block1_ret"].to_numpy()
    block2_ret = ind["block2_ret"].to_numpy()
    roll_max_close = ind["roll_max_close"].to_numpy()
    R = ind["R"].to_numpy()
    close_vals = close.to_numpy()

    n = len(df)
    window = 2 * k

    # Senal de decision en t (antes de filtrar la barra de 00:00)
    valid = np.arange(n) >= window
    cond_blocks = np.where(valid, (block1_ret > 0) & (block2_ret > 0), False)
    cond_max = np.where(valid, close_vals >= roll_max_close, False)
    signal_cond = cond_blocks & cond_max

    hours = np.array([ts.hour for ts in df.index])
    operable = hours != 0

    # La barra de 00:00 no puede ser barra de decision: si la senal cae ahi, se descarta.
    signal_cond = signal_cond & operable

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_entry = False
    pending_exit = False

    R_frozen = 0.0
    close_t_decision = 0.0
    bars_held = 0

    for i in range(n):
        op = operable[i]

        # 1) Ejecutar salida pendiente en la primera barra operable posterior.
        if pending_exit and op:
            exits[i] = True
            pending_exit = False
            in_position = False

        # 2) Ejecutar entrada pendiente en la primera barra operable posterior,
        #    solo si no hay posicion abierta.
        if pending_entry and op and not in_position:
            entries[i] = True
            pending_entry = False
            in_position = True
            bars_held = 0
            R_frozen = R_pending
            close_t_decision = close_pending

        # 3) Mientras hay posicion abierta, controlar invalidacion y tenencia.
        if in_position:
            bars_held += 1
            if not pending_exit:
                nivel_inval = close_t_decision - inval_f * R_frozen
                breach = close_vals[i] < nivel_inval
                time_exit = bars_held >= hold
                if breach or time_exit:
                    pending_exit = True

        # 4) Nueva senal de decision en t=i: solo si no hay posicion ni
        #    entrada/salida pendiente (una sola posicion a la vez).
        if signal_cond[i] and (not in_position) and (not pending_entry) and (not pending_exit):
            pending_entry = True
            R_pending = R[i]
            close_pending = close_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s