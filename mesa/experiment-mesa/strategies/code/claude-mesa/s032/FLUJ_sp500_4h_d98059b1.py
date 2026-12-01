import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_win": (8, 22, "int"),
    "c_min": (6, 16, "int"),
    "n_med": (60, 140, "int"),
    "hold_max": (6, 22, "int"),
    "break_mult": (1.6, 2.4, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_win, c_min, n_med, hold_max, break_mult):
    tr = _true_range(df)
    # mediana de los n_med rangos verdaderos PREVIOS (excluye la barra actual)
    med_tr = tr.shift(1).rolling(window=n_med, min_periods=n_med).median()

    comprimida = (tr < med_tr).astype(float)
    comprimida = comprimida.where(med_tr.notna())

    c = comprimida.rolling(window=n_win, min_periods=n_win).sum()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["mediana_tr"] = med_tr
    out["comprimida"] = comprimida
    out["conteo_compresion"] = c
    return out


def generate_signals(df, n_win, c_min, n_med, hold_max, break_mult):
    ind = indicators(df, n_win, c_min, n_med, hold_max, break_mult)
    c = ind["conteo_compresion"]
    tr = ind["true_range"]
    med_tr = ind["mediana_tr"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # hora del bróker: se usa el índice si tiene atributo hour, si no se asume operable
    if hasattr(df.index, "hour"):
        hour = df.index.hour.to_numpy()
    else:
        hour = np.full(n, -1)

    c_vals = c.to_numpy()
    tr_vals = tr.to_numpy()
    med_vals = med_tr.to_numpy()

    c_ge = c_vals >= c_min
    c_prev_lt = np.empty(n, dtype=bool)
    c_prev_lt[0] = False
    c_prev_lt[1:] = c_vals[:-1] < c_min

    valid_c = ~np.isnan(c_vals)
    valid_c_prev = np.empty(n, dtype=bool)
    valid_c_prev[0] = False
    valid_c_prev[1:] = ~np.isnan(c_vals[:-1])

    operable = hour != 0

    in_position = False
    entry_idx = -1
    pending_exit = False

    for t in range(n):
        if not in_position:
            cond_cross = (
                valid_c[t]
                and valid_c_prev[t]
                and c_ge[t]
                and c_prev_lt[t]
                and operable[t]
            )
            if cond_cross:
                entries[t] = True
                in_position = True
                entry_idx = t
                pending_exit = False
        else:
            bars_held = t - entry_idx
            break_cond = (not np.isnan(med_vals[t])) and (
                tr_vals[t] > break_mult * med_vals[t]
            )
            time_cond = bars_held >= hold_max

            if pending_exit:
                if operable[t]:
                    exits[t] = True
                    in_position = False
                    pending_exit = False
                # si no es operable, se mantiene pendiente hasta la próxima barra de hora 4
            else:
                if break_cond or time_cond:
                    if operable[t]:
                        exits[t] = True
                        in_position = False
                    else:
                        pending_exit = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits