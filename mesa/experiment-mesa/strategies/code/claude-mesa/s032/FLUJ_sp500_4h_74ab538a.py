import pandas as pd
import numpy as np

PARAM_SPACE = {
    "c_min": (3, 8, "int"),
    "n_med": (20, 100, "int"),
    "hold_max": (3, 15, "int"),
    "break_mult": (1.3, 3.0, "float"),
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


def indicators(df, c_min, n_med, hold_max, break_mult):
    tr = _true_range(df)

    # Mediana de los n_med rangos verdaderos PREVIOS (excluye la barra actual).
    med_tr = tr.shift(1).rolling(window=n_med, min_periods=n_med).median()

    comprimida = (tr < med_tr).astype(float)
    # Conteo de barras comprimidas en las últimas 9 barras cerradas (incluye actual).
    c = comprimida.rolling(window=9, min_periods=9).sum()

    hora = df.index.hour
    operable = (hora != 0).astype(float)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["mediana_tr"] = med_tr
    out["comprimida"] = comprimida
    out["conteo_c"] = c
    out["operable"] = operable
    out["ruptura_umbral"] = med_tr * break_mult
    return out


def generate_signals(df, c_min, n_med, hold_max, break_mult):
    ind = indicators(df, c_min, n_med, hold_max, break_mult)

    c = ind["conteo_c"]
    c_prev = c.shift(1)
    operable = ind["operable"].astype(bool)

    cruce_al_alza = (c >= c_min) & (c_prev < c_min)
    cruce_al_alza = cruce_al_alza.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    tr_vals = ind["true_range"].to_numpy()
    med_vals = ind["mediana_tr"].to_numpy()
    operable_vals = operable.to_numpy()
    cruce_vals = cruce_al_alza.to_numpy()

    in_position = False
    entry_idx = -1

    for t in range(n):
        if not in_position:
            if cruce_vals[t] and operable_vals[t]:
                entries[t] = True
                in_position = True
                entry_idx = t
        else:
            if not operable_vals[t]:
                continue

            bars_held = t - entry_idx
            ruptura = (not np.isnan(med_vals[t])) and tr_vals[t] > break_mult * med_vals[t]
            tiempo_cumplido = bars_held >= hold_max

            if ruptura or tiempo_cumplido:
                exits[t] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits