import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 10, "int"),
    "dia_entrada": (1, 2, "int"),
    "n_filtro": (10, 60, "int"),
    "hold_bars": (12, 96, "int"),
    "tolerancia_hora": (0, 2, "int"),
}


def indicators(df, hora_entrada, dia_entrada, n_filtro, hold_bars, tolerancia_hora):
    close = df["close"]

    sma_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()
    min_filtro = df["low"].rolling(window=n_filtro, min_periods=n_filtro).min()

    hora = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    diff_hora = (hora - hora_entrada).abs()
    en_ventana_horaria = diff_hora <= tolerancia_hora
    en_dia = dow == dia_entrada

    out = pd.DataFrame(index=df.index)
    out["sma_filtro"] = sma_filtro
    out["min_filtro"] = min_filtro
    out["hora"] = hora
    out["dow"] = dow
    out["en_ventana_horaria"] = en_ventana_horaria
    out["en_dia"] = en_dia
    out["debajo_sma"] = close < sma_filtro
    return out


def generate_signals(df, hora_entrada, dia_entrada, n_filtro, hold_bars, tolerancia_hora):
    close = df["close"]
    n = len(df)

    ind = indicators(df, hora_entrada, dia_entrada, n_filtro, hold_bars, tolerancia_hora)

    sma_filtro = ind["sma_filtro"]
    min_filtro = ind["min_filtro"]
    en_ventana_horaria = ind["en_ventana_horaria"]
    en_dia = ind["en_dia"]

    filtro_valido = sma_filtro.notna() & min_filtro.notna()
    condicion_calendario = en_dia & en_ventana_horaria
    condicion_precio = close < sma_filtro

    entries_raw = (condicion_calendario & condicion_precio & filtro_valido).to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    min_filtro_vals = min_filtro.to_numpy()

    in_position = False
    entry_idx = -1
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            emergencia = close_vals[i] < stop_level
            por_tiempo = bars_held >= hold_bars
            if emergencia or por_tiempo:
                exits[i] = True
                in_position = False
                entry_idx = -1
                stop_level = -np.inf
                continue

        if not in_position and entries_raw[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            stop_level = min_filtro_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s