import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (4, 6, "int"),
    "hora_entrada": (14, 22, "int"),
    "n_filtro": (5, 60, "int"),
    "dia_salida": (0, 2, "int"),
    "hora_salida": (2, 12, "int"),
}


def indicators(df, dia_entrada, hora_entrada, n_filtro, dia_salida, hora_salida):
    close = df["close"]
    sma_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(index=df.index)
    out["sma_filtro"] = sma_filtro
    out["dow"] = dow
    out["hour"] = hour
    out["close_vs_sma"] = close - sma_filtro
    return out


def generate_signals(df, dia_entrada, hora_entrada, n_filtro, dia_salida, hora_salida):
    close = df["close"]
    idx = df.index

    sma_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_entry_slot = (dow == dia_entrada) & (hour == hora_entrada)
    filtro_ok = close <= sma_filtro

    entries = is_entry_slot & filtro_ok
    entries = entries.fillna(False)

    is_exit_slot = (dow == dia_salida) & (hour == hora_salida)

    hold_max = 96  # barras 1h de proteccion (4 dias) si no llega el corte de salida

    exits = pd.Series(False, index=idx)

    in_position = False
    bars_since_entry = 0

    entries_arr = entries.to_numpy()
    exit_slot_arr = is_exit_slot.to_numpy()
    exits_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if in_position:
            bars_since_entry += 1
            if exit_slot_arr[i] or bars_since_entry >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits