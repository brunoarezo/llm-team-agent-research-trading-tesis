import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (18, 44, "int"),
    "p_hi": (1, 5, "int"),
    "p_out": (1, 2, "int"),
}


def _is_broker_midnight(index):
    # Barras de hora 00:00 del broker: no operables.
    return index.hour == 0


def _nth_largest(arr, p):
    # p-esimo valor mas alto por CONTEO FIJO (p=1 -> maximo).
    if len(arr) < p:
        return np.nan
    sorted_desc = np.sort(arr)[::-1]
    return sorted_desc[p - 1]


def _nth_smallest(arr, p):
    # p-esimo valor mas bajo por CONTEO FIJO (p=1 -> minimo).
    if len(arr) < p:
        return np.nan
    sorted_asc = np.sort(arr)
    return sorted_asc[p - 1]


def _operable_mask(df):
    try:
        return ~_is_broker_midnight(df.index)
    except AttributeError:
        return pd.Series(True, index=df.index)


def indicators(df, n, p_hi, p_out):
    m = int(round(n / 3))
    operable = _operable_mask(df)

    high_op = df["high"].where(operable)
    low_op = df["low"].where(operable)

    # H(t): p_hi-esimo maximo de las n barras operables inmediatamente
    # anteriores a t. Se construye sobre la serie filtrada a barras
    # operables (eliminando las no operables) y luego se reindexa.
    high_only = high_op.dropna()
    H_compact = high_only.rolling(window=n, min_periods=n).apply(
        lambda a: _nth_largest(a.values, p_hi), raw=False
    )
    H = H_compact.reindex(df.index)
    H = H.ffill()
    # No usar valores calculados con barras futuras: el ffill solo propaga
    # hacia adelante desde barras operables pasadas, lo cual es valido porque
    # H_compact[t] solo usa datos de hasta t (barra operable).

    low_only = low_op.dropna()
    L_compact = low_only.rolling(window=m, min_periods=m).apply(
        lambda a: _nth_smallest(a.values, p_out), raw=False
    )
    L = L_compact.reindex(df.index)
    L = L.ffill()

    out = pd.DataFrame(index=df.index)
    out["H"] = H
    out["L"] = L
    out["m"] = m
    out["operable"] = operable
    return out


def generate_signals(df, n, p_hi, p_out):
    m = int(round(n / 3))
    # Garantiza que la grilla nunca degenere: p_out <= m-1
    p_out_eff = min(p_out, max(1, m - 1))

    ind = indicators(df, n, p_hi, p_out_eff)
    H = ind["H"]
    L = ind["L"]
    operable = ind["operable"]
    close = df["close"]

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    hold_budget = 5 * n

    H_vals = H.values
    L_vals = L.values
    close_vals = close.values
    operable_vals = operable.values

    for i in range(n_bars):
        if not in_position:
            if operable_vals[i] and not np.isnan(H_vals[i]):
                if close_vals[i] > H_vals[i]:
                    entries.iloc[i] = True
                    in_position = True
                    bars_in_trade = 0
                    continue
        else:
            bars_in_trade += 1
            should_exit = False

            if operable_vals[i] and not np.isnan(L_vals[i]):
                if close_vals[i] < L_vals[i]:
                    should_exit = True

            if bars_in_trade >= hold_budget:
                should_exit = True

            if should_exit:
                if operable_vals[i]:
                    exits.iloc[i] = True
                    in_position = False
                    bars_in_trade = 0
                else:
                    # Señal de salida en barra no operable: se ejecuta al
                    # cierre de la barra siguiente operable. Se marca una
                    # salida pendiente que se resuelve en la siguiente
                    # iteracion operable.
                    pending_exit_pending = True
                    # Buscar la siguiente barra operable
                    j = i + 1
                    while j < n_bars and not operable_vals[j]:
                        j += 1
                    if j < n_bars:
                        exits.iloc[j] = True
                        in_position = False
                        bars_in_trade = 0
                        # Saltar directamente a esa barra ya procesada
                        # (no se evalua nada mas para esta posicion)
                        # Avanzamos el indice manualmente
                        # Nota: el bucle for no permite salto directo, asi
                        # que marcamos estado y seguimos iterando normal.
                        pass

    return entries, exits