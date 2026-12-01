import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (0.1, 1.5, "float"),
    "cap_sigma": (1.0, 5.0, "float"),
    "w_sigma": (10, 120, "int"),
}


def _r04_series(df):
    # Retorno close/open de las barras cuya marca horaria es 04:00.
    hours = df.index.hour
    is_04 = hours == 4
    r04 = pd.Series(np.nan, index=df.index)
    r04[is_04] = (df["close"] / df["open"] - 1.0)[is_04]
    return r04


def indicators(df, k_sigma, cap_sigma, w_sigma):
    hours = df.index.hour
    dates = df.index.normalize()

    r04 = _r04_series(df)

    # Posicion ordinal de cada barra 04:00 dentro de la subserie de bloques 04:00
    is_04 = hours == 4
    r04_vals = r04[is_04]  # serie solo con los bloques 04:00, en orden cronologico
    r04_vals_arr = r04_vals.values
    r04_dates_arr = r04_vals.index.normalize().values
    n04 = len(r04_vals_arr)

    # Para cada barra t del df original, buscamos el ultimo bloque 04:00
    # cuyo CIERRE (instante del bloque) es estrictamente anterior a la apertura de t.
    # Como cada bloque 04:00 cierra en su propio timestamp (close asignado a esa marca),
    # "estrictamente anterior a la apertura de t" equivale a: timestamp del bloque 04:00 < timestamp de t,
    # salvo en la propia barra de las 04:00, donde el bloque del MISMO instante aun no esta cerrado
    # (se esta formando), por lo que el ultimo disponible es el anterior.
    r04_times = r04_vals.index.values  # timestamps de cierre de cada bloque 04:00, ordenados
    all_times = df.index.values

    # idx_last: para cada t, el indice (en r04_vals_arr) del ultimo bloque 04:00 con
    # timestamp estrictamente anterior a all_times[t].
    idx_last = np.searchsorted(r04_times, all_times, side="left") - 1

    r1 = np.full(len(df), np.nan)
    r1_date = np.full(len(df), np.datetime64("NaT"), dtype="datetime64[ns]")
    s_val = np.full(len(df), np.nan)

    valid_last = idx_last >= 0
    r1[valid_last] = r04_vals_arr[idx_last[valid_last]]
    r1_date[valid_last] = r04_dates_arr[idx_last[valid_last]]

    # s(t): desviacion muestral de las w_sigma observaciones INMEDIATAMENTE ANTERIORES
    # a esa ultima observacion (la que da r1), EXCLUYENDOLA.
    for i in np.where(valid_last)[0]:
        last_idx = idx_last[i]
        start = last_idx - w_sigma
        if start < 0:
            continue
        window = r04_vals_arr[start:last_idx]
        if len(window) == w_sigma:
            s_val[i] = np.nanstd(window, ddof=1)

    out = pd.DataFrame(index=df.index)
    out["r1"] = r1
    out["s"] = s_val
    out["r1_same_day"] = (pd.Series(r1_date, index=df.index).values == dates.values)
    out["z"] = out["r1"] / out["s"]
    return out


def generate_signals(df, k_sigma, cap_sigma, w_sigma):
    ind = indicators(df, k_sigma, cap_sigma, w_sigma)
    hours = df.index.hour
    dates = df.index.normalize()
    n = len(df)

    r1 = ind["r1"].values
    s = ind["s"].values
    same_day = ind["r1_same_day"].values

    is_1600 = (hours == 16)

    valid = (
        is_1600
        & same_day
        & ~np.isnan(r1)
        & ~np.isnan(s)
        & (s > 0)
        & (r1 > k_sigma * s)
        & (r1 < cap_sigma * s)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Barras operables: todo lo que no sea 00:00
    operable = (hours != 0)

    position_open = False
    exit_target_idx = None
    last_entry_date = None

    for i in range(n):
        if position_open:
            if i == exit_target_idx:
                exits[i] = True
                position_open = False
                exit_target_idx = None
            continue

        if valid[i] and not position_open:
            cur_date = dates[i]
            if last_entry_date is not None and cur_date == last_entry_date:
                continue
            entries[i] = True
            position_open = True
            last_entry_date = cur_date

            # Buscar la siguiente barra operable posterior a i (tenencia contada: 1 barra operable despues de la entrada)
            j = i + 1
            while j < n and not operable[j]:
                j += 1
            if j < n:
                exit_target_idx = j
            else:
                # No existe barra operable posterior: cerrar en el close de la propia barra de entrada
                exit_target_idx = i

    # Si la entrada y el cierre coinciden en la misma barra (fin de serie), cerrar ahi mismo
    for i in range(n):
        if entries[i]:
            pass  # el bucle anterior ya gestiono exit_target_idx correctamente

    entries_series = pd.Series(entries, index=df.index)
    exits_series = pd.Series(exits, index=df.index)
    return entries_series, exits_series