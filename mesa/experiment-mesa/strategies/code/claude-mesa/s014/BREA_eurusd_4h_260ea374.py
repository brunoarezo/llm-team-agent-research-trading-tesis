import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (20, 80, "int"),
    "p_hi": (1, 8, "int"),
    "p_out": (1, 4, "int"),
}


def _operable_mask(df):
    # Barras de las 00:00 del broker (corte de rollover): no operables en eurusd 4h
    return df.index.hour != 0


def _nth_largest_rolling(s, window, k):
    k = min(k, window)

    def f(x):
        if len(x) < window:
            return np.nan
        return np.sort(x)[-k]

    return s.rolling(window=window, min_periods=window).apply(f, raw=True)


def _nth_smallest_rolling(s, window, k):
    k = min(k, window)

    def f(x):
        if len(x) < window:
            return np.nan
        return np.sort(x)[k - 1]

    return s.rolling(window=window, min_periods=window).apply(f, raw=True)


def _build_order_stat(df, col, window, k, largest, op_mask):
    # Serie compacta: solo barras operables, en su orden cronologico real
    compact = df[col][op_mask]
    if largest:
        incl = _nth_largest_rolling(compact, window, k)
    else:
        incl = _nth_smallest_rolling(compact, window, k)

    # excl: valor usando las 'window' barras operables ANTERIORES a cada barra operable
    # (excluye la propia barra -> se usa cuando t es operable)
    excl = incl.shift(1)
    excl_full = excl.reindex(df.index)

    # incl_ffill: ultimo valor conocido (inclusivo de la ultima barra operable <= t)
    # propagado hacia adelante -> se usa cuando t NO es operable (00:00), ya que en
    # ese caso la ultima barra operable es, por definicion, estrictamente anterior a t
    incl_ffill_full = incl.reindex(df.index, method="ffill")

    return excl_full.where(op_mask, incl_ffill_full)


def indicators(df, n, p_hi, p_out):
    op_mask = pd.Series(_operable_mask(df), index=df.index)
    m = max(1, round(n / 3))
    p_out_eff = min(p_out, max(1, m - 1))

    H = _build_order_stat(df, "high", n, p_hi, True, op_mask)
    L = _build_order_stat(df, "low", m, p_out_eff, False, op_mask)

    out = pd.DataFrame(index=df.index)
    out["H"] = H
    out["L"] = L
    out["m"] = float(m)
    out["operable"] = op_mask.astype(float)
    return out


def generate_signals(df, n, p_hi, p_out):
    ind = indicators(df, n, p_hi, p_out)
    H = ind["H"]
    L = ind["L"]
    op_mask = ind["operable"].astype(bool)
    close = df["close"]

    # Entrada: umbral unico anidado, solo evaluable en barras operables.
    # Si cae en barra de 00:00 simplemente no se genera (op_mask=False); la
    # barra siguiente se reevalua con su propio H(t), cumpliendo el reenvio.
    entry_cond = (close > H) & op_mask & H.notna()

    # Salida: se evalua en TODAS las barras (son precios reales), pero si el
    # disparo cae en una barra de 00:00 se difiere al cierre de la barra
    # siguiente en vez de ejecutarse de inmediato.
    exit_raw = (close < L) & L.notna()
    is_zero = ~op_mask
    trigger_on_zero = exit_raw & is_zero
    deferred = trigger_on_zero.shift(1).fillna(False)
    exit_cond = (exit_raw & op_mask) | deferred

    max_hold = 5 * n  # presupuesto de ciclo constante

    idx = df.index
    nbars = len(idx)
    entries = np.zeros(nbars, dtype=bool)
    exits = np.zeros(nbars, dtype=bool)

    entry_arr = entry_cond.to_numpy()
    exit_arr = exit_cond.to_numpy()

    in_position = False
    entry_i = -1
    for i in range(nbars):
        if in_position:
            bars_held = i - entry_i
            if exit_arr[i] or bars_held >= max_hold:
                exits[i] = True
                in_position = False
                entry_i = -1
        else:
            if entry_arr[i]:
                entries[i] = True
                in_position = True
                entry_i = i

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s