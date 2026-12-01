import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_canal": (10, 30, "int"),
    "w_comp": (4, 16, "int"),
    "hold_max": (20, 90, "int"),
    "w_exit": (8, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_canal, w_comp, hold_max, w_exit):
    close = df["close"]
    low = df["low"]

    tr = _true_range(df)

    # Techo de cierres: maximo de close(i-1) .. close(i-n_canal), sin incluir la barra actual
    c_max = close.shift(1).rolling(window=n_canal, min_periods=n_canal).max()

    # Ventana reciente de TR: de i-w_comp a i-1 (no incluye la barra actual)
    tr_rec = tr.shift(1).rolling(window=w_comp, min_periods=w_comp).mean()

    # Ventana anterior contigua: de i-2*w_comp a i-w_comp-1
    tr_ant = tr.shift(1 + w_comp).rolling(window=w_comp, min_periods=w_comp).mean()

    # Minimo de low para la salida: low(i-1) .. low(i-w_exit)
    exit_floor = low.shift(1).rolling(window=w_exit, min_periods=w_exit).min()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["c_max"] = c_max
    out["tr_rec"] = tr_rec
    out["tr_ant"] = tr_ant
    out["exit_floor"] = exit_floor
    out["compression_ok"] = (tr_rec < tr_ant).astype(float)
    out["breakout_ok"] = (close > c_max).astype(float)

    return out


def generate_signals(df, n_canal, w_comp, hold_max, w_exit):
    close = df["close"]
    idx = df.index
    n = len(df)

    ind = indicators(df, n_canal, w_comp, hold_max, w_exit)
    c_max = ind["c_max"]
    tr_rec = ind["tr_rec"]
    tr_ant = ind["tr_ant"]
    exit_floor = ind["exit_floor"]

    # Hora del broker: filtro de barras de 00:00
    try:
        hours = idx.hour
        is_midnight = pd.Series(hours == 0, index=idx)
    except AttributeError:
        is_midnight = pd.Series(False, index=idx)

    # Condicion base de entrada: quiebre del techo de cierres + compresion ordinal
    min_hist = 2 * w_comp + n_canal
    raw_signal = (close > c_max) & (tr_rec < tr_ant)
    raw_signal = raw_signal.fillna(False)

    valid_from = np.arange(n) >= min_hist
    raw_signal = raw_signal & pd.Series(valid_from, index=idx)

    # No abrir en barras de 00:00: se retrasa la entrada a la barra siguiente
    # sin permitir que condiciones cumplidas a las 00:00 se "arrastren" si dejan
    # de cumplirse despues; se evalua en cada barra si NO es medianoche.
    entry_allowed = raw_signal & (~is_midnight)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_signal_vals = raw_signal.to_numpy()
    entry_allowed_vals = entry_allowed.to_numpy()
    is_midnight_vals = is_midnight.to_numpy()
    close_vals = close.to_numpy()
    exit_floor_vals = exit_floor.to_numpy()

    in_position = False
    entry_bar = -1
    pending_exit = False  # salida pendiente de ejecutar en la barra siguiente (por medianoche)

    for i in range(n):
        if not in_position:
            # Si estamos a medianoche y la señal cruda se cumple, esperamos a la
            # barra siguiente; si la señal cruda NO se cumple a medianoche, no hay
            # nada que arrastrar (se vuelve a evaluar de cero en la siguiente barra,
            # que es lo que ya hace raw_signal al evaluarse por barra).
            if entry_allowed_vals[i]:
                entries[i] = True
                in_position = True
                entry_bar = i
                pending_exit = False
            elif is_midnight_vals[i] and raw_signal_vals[i]:
                # Señal cumplida en medianoche: se re-evalua en la barra siguiente.
                # No se hace nada especial aqui; si en la barra siguiente la condicion
                # (recalculada con sus propios datos) sigue cumpliendose, raw_signal
                # de esa barra ya lo reflejara y se abrira alli.
                pass
        else:
            bars_since_entry = i - entry_bar
            if bars_since_entry <= 0:
                # no evaluar salida en la propia barra de entrada
                continue

            cond_exit = (not np.isnan(exit_floor_vals[i])) and (close_vals[i] < exit_floor_vals[i])
            cond_time = bars_since_entry >= hold_max

            if pending_exit:
                # la salida se habia disparado en una barra de medianoche; se ejecuta ahora
                if not is_midnight_vals[i]:
                    exits[i] = True
                    in_position = False
                    pending_exit = False
                    entry_bar = -1
                # si volviera a ser medianoche (no deberia pasar con barras 4h),
                # se mantiene pendiente
                continue

            if cond_exit or cond_time:
                if is_midnight_vals[i]:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    entry_bar = -1

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)

    return entries_s, exits_s