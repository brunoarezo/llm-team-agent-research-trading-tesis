import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "h_ini": (20, 24, "int"),
    "dur": (4, 10, "int"),
    "n_deb": (2, 6, "int"),
    "n_tend": (100, 300, "int"),
    "h_out": (4, 10, "int"),
}


def _session_hours(df, h_ini, dur):
    # Horas (UTC) que pertenecen a la ventana nocturna [h_ini, h_ini+dur) mod 24
    hours = df.index.hour
    offsets = np.arange(dur) % 24
    valid_hours = set(int((h_ini + o) % 24) for o in offsets)
    mask = np.isin(hours, list(valid_hours))
    return mask


def indicators(df, h_ini, dur, n_deb, n_tend, h_out):
    close = df["close"]

    # Retorno acumulado de las ultimas n_deb barras cerradas (debilidad reciente)
    ret_n = close.pct_change(n_deb)

    # Media movil de tendencia estructural, usando solo info hasta la barra anterior
    sma_tend = close.rolling(n_tend, min_periods=n_tend).mean().shift(1)

    # Flags auxiliares continuos
    hour = df.index.to_series().dt.hour
    in_night_window = pd.Series(_session_hours(df, h_ini, dur), index=df.index).astype(float)
    is_out_hour = (hour == (h_out % 24)).astype(float)

    out = pd.DataFrame(
        {
            "ret_n": ret_n,
            "sma_tend": sma_tend,
            "close": close,
            "in_night_window": in_night_window,
            "is_out_hour": is_out_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, h_ini, dur, n_deb, n_tend, h_out):
    ind = indicators(df, h_ini, dur, n_deb, n_tend, h_out)

    close = df["close"]
    idx = df.index

    ret_n = ind["ret_n"]
    sma_tend = ind["sma_tend"]
    in_night_window = ind["in_night_window"].astype(bool)
    is_out_hour = ind["is_out_hour"].astype(bool)

    day = idx.normalize()

    # --- Condiciones de entrada ---
    debilidad = ret_n < 0
    sobre_tendencia = close > sma_tend
    base_entry_cond = in_night_window & debilidad & sobre_tendencia & sma_tend.notna() & ret_n.notna()

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    # Agrupar por dia natural UTC: una sola entrada por dia, la primera barra
    # candidata (ventana nocturna + condiciones) dentro de ese dia.
    df_tmp = pd.DataFrame({"day": day, "cond": base_entry_cond.values}, index=idx)

    entered_days = set()
    entry_positions = []

    cond_arr = df_tmp["cond"].values
    day_arr = df_tmp["day"].values

    n = len(idx)
    hold_max = 10

    i = 0
    in_position = False
    entry_idx_pos = -1

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    while i < n:
        if not in_position:
            d = day_arr[i]
            if cond_arr[i] and d not in entered_days:
                entries_arr[i] = True
                entered_days.add(d)
                in_position = True
                entry_idx_pos = i
        else:
            # buscar salida: hora de salida h_out o maximo hold_max barras
            bars_held = i - entry_idx_pos
            hour_i = idx[i].hour
            if hour_i == (h_out % 24) or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
        i += 1

    # Si quedo una posicion abierta al final de los datos, cerrarla en la ultima barra
    if in_position:
        exits_arr[n - 1] = True

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits