import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (24, 160, "int"),
    "p_hi": (2, 15, "int"),
    "p_out": (2, 10, "int"),
}


def _nth_highest(arr, p):
    # p-esimo valor mas alto (1 = maximo) de un arreglo sin NaN
    s = np.sort(arr)[::-1]
    p = min(p, len(s))
    return s[p - 1]


def _nth_lowest(arr, p):
    # p-esimo valor mas bajo (1 = minimo) de un arreglo sin NaN
    s = np.sort(arr)
    p = min(p, len(s))
    return s[p - 1]


def _compute_levels(df, n, p_hi, p_out):
    n = int(n)
    p_hi_eff = int(max(1, min(p_hi, n)))
    m = int(round(n / 3))
    m = max(m, 2)
    p_out_eff = int(max(1, min(p_out, m - 1)))

    # Barras operables: se excluyen las de hora 00:00 del broker
    tradable = pd.Series(df.index.hour != 0, index=df.index)

    high_op = df.loc[tradable, "high"]
    low_op = df.loc[tradable, "low"]

    # H(t): p_hi-esimo valor mas alto de los n MAXIMOS operables
    # inmediatamente anteriores a t (shift(1) excluye la barra actual).
    H_op = (
        high_op.shift(1)
        .rolling(window=n, min_periods=n)
        .apply(lambda a: _nth_highest(a, p_hi_eff), raw=True)
    )

    # L(t): p_out-esimo valor mas bajo de los m MINIMOS operables
    # inmediatamente anteriores a t.
    L_op = (
        low_op.shift(1)
        .rolling(window=m, min_periods=m)
        .apply(lambda a: _nth_lowest(a, p_out_eff), raw=True)
    )

    H = H_op.reindex(df.index)
    L = L_op.reindex(df.index)

    return H, L, tradable, m


def indicators(df, n, p_hi, p_out):
    H, L, tradable, m = _compute_levels(df, n, p_hi, p_out)
    out = pd.DataFrame(
        {
            "H": H,
            "L": L,
            "tradable": tradable.astype(float),
            "m": float(m),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, p_hi, p_out):
    n = int(n)
    H, L, tradable, m = _compute_levels(df, n, p_hi, p_out)

    close = df["close"]
    idx = df.index
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    max_hold = 5 * n

    position_open = False
    bars_held = 0

    close_vals = close.values
    h_vals = H.values
    l_vals = L.values
    tr_vals = tradable.values

    for i in range(len(idx)):
        if position_open:
            bars_held += 1
            cond_exit = False
            if tr_vals[i] and not np.isnan(l_vals[i]):
                cond_exit = close_vals[i] < l_vals[i]
            cond_timeout = bars_held >= max_hold
            if cond_exit or cond_timeout:
                exits.iloc[i] = True
                position_open = False
                bars_held = 0
        else:
            cond_entry = False
            if tr_vals[i] and not np.isnan(h_vals[i]):
                cond_entry = close_vals[i] > h_vals[i]
            if cond_entry:
                entries.iloc[i] = True
                position_open = True
                bars_held = 0

    return entries, exits