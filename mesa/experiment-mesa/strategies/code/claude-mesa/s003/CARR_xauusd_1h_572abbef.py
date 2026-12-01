import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_run": (3, 8, "int"),
    "n_ref": (24, 96, "int"),
    "rec": (0.5, 2.5, "float"),
    "hold_max": (20, 90, "int"),
}


def indicators(df, k_run, n_ref, rec, hold_max):
    close = df["close"]
    low = df["low"]

    k_run = int(k_run)
    n_ref = int(n_ref)
    hold_max = int(hold_max)

    # Racha de descensos consecutivos terminada en t-1 (comparaciones sobre
    # barras estrictamente anteriores a t): descending_run[t] cuenta cuantos
    # pasos consecutivos hacia atras desde t-1 cumplen close[t-i] < close[t-i-1]
    down_step = (close < close.shift(1)).astype(float)
    # racha de bajadas consecutivas terminando en la barra anterior (shift 1
    # para que en la barra t solo se usen datos hasta t-1)
    run_len = pd.Series(0.0, index=df.index)
    counter = 0
    down_arr = down_step.values
    run_arr = np.zeros(len(df))
    for i in range(len(df)):
        if i == 0:
            counter = 0
        else:
            if down_arr[i] == 1:
                counter += 1
            else:
                counter = 0
        run_arr[i] = counter
    run_len = pd.Series(run_arr, index=df.index)
    # run_len[j] = numero de descensos consecutivos close[j-i] < close[j-i-1]
    # terminando en la barra j. Para la barra t necesitamos que la racha de
    # longitud k_run este completa en t-1, es decir run_len.shift(1) >= k_run
    racha_ok = (run_len.shift(1) >= k_run).astype(float)

    # L0 = min(low[t-k_run .. t-1])
    l0 = low.shift(1).rolling(window=k_run, min_periods=k_run).min()

    # referencia: minimo de low de las n_ref barras cerradas hasta t-1 inclusive
    ref_min = low.shift(1).rolling(window=n_ref, min_periods=n_ref).min()

    reprecio_ok = (l0 <= ref_min + 1e-12).astype(float)

    # C0 = close[t-k_run-1]
    c0 = close.shift(k_run + 1)
    depth = c0 - l0

    giro_ok = (close > close.shift(1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["run_len"] = run_len
    out["racha_ok"] = racha_ok
    out["l0"] = l0
    out["ref_min"] = ref_min
    out["reprecio_ok"] = reprecio_ok
    out["c0"] = c0
    out["depth"] = depth
    out["giro_ok"] = giro_ok
    out["rec_level"] = close + rec * depth  # nivel objetivo referencial (informativo)
    out["hold_max_param"] = float(hold_max)
    return out


def generate_signals(df, k_run, n_ref, rec, hold_max):
    close = df["close"]
    low = df["low"]

    k_run = int(k_run)
    n_ref = int(n_ref)
    hold_max = int(hold_max)

    ind = indicators(df, k_run, n_ref, rec, hold_max)

    racha_ok = ind["racha_ok"] == 1.0
    reprecio_ok = ind["reprecio_ok"] == 1.0
    giro_ok = ind["giro_ok"] == 1.0
    l0 = ind["l0"]
    c0 = ind["c0"]
    depth = ind["depth"]

    depth_ok = depth > 0

    raw_entry = racha_ok & reprecio_ok & giro_ok & depth_ok & l0.notna() & c0.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    E = np.nan
    L0_frozen = np.nan
    D_frozen = np.nan

    close_arr = close.values
    raw_entry_arr = raw_entry.values
    l0_arr = l0.values
    depth_arr = depth.values

    for t in range(n):
        if in_position:
            c = close_arr[t]
            stop_level = L0_frozen - 0.25 * D_frozen
            target_level = E + rec * D_frozen
            bars_held = t - entry_idx
            invalidado = c <= stop_level
            objetivo = c >= target_level
            tiempo = bars_held >= hold_max

            if invalidado:
                exits.iat[t] = True
                in_position = False
            elif objetivo:
                exits.iat[t] = True
                in_position = False
            elif tiempo:
                exits.iat[t] = True
                in_position = False
        else:
            if raw_entry_arr[t]:
                entries.iat[t] = True
                in_position = True
                entry_idx = t
                E = close_arr[t]
                L0_frozen = l0_arr[t]
                D_frozen = depth_arr[t]

    return entries, exits