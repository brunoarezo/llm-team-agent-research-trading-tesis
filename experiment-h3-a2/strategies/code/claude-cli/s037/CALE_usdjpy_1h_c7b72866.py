import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (0, 6, "int"),
    "vent_horas": (2, 6, "int"),
    "dia_ini": (2, 4, "int"),
    "n_ma": (5, 40, "int"),
    "hold_bars": (1, 6, "int"),
}

def indicators(df, hora_ini, vent_horas, dia_ini, n_ma, hold_bars):
    close = df["close"]
    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    hora = df.index.hour
    dia = df.index.dayofweek

    hora_fin = (hora_ini + vent_horas) % 24
    if hora_fin > hora_ini:
        en_ventana_horaria = (hora >= hora_ini) & (hora < hora_fin)
    else:
        en_ventana_horaria = (hora >= hora_ini) | (hora < hora_fin)

    dia_fin = (dia_ini + 1) % 7
    en_bloque_dia = (dia == dia_ini) | (dia == dia_fin)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["dist_close_ma"] = close - ma
    out["en_ventana_horaria"] = en_ventana_horaria.astype(float)
    out["en_bloque_dia"] = en_bloque_dia.astype(float)
    out["hora"] = hora.astype(float)
    return out

def generate_signals(df, hora_ini, vent_horas, dia_ini, n_ma, hold_bars):
    close = df["close"]
    ind = indicators(df, hora_ini, vent_horas, dia_ini, n_ma, hold_bars)

    ma_prev = ind["ma"].shift(1)
    close_prev = close.shift(1)
    concesion_precio = close_prev < ma_prev

    en_ventana_horaria = ind["en_ventana_horaria"].astype(bool)
    en_bloque_dia_actual = ind["en_bloque_dia"].astype(bool)
    en_bloque_dia_prev = en_bloque_dia_actual.shift(1).fillna(False).astype(bool)

    entries = en_ventana_horaria & en_bloque_dia_prev & concesion_precio
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    ventana_termina = en_ventana_horaria & (~en_ventana_horaria.shift(-1).fillna(False).infer_objects(copy=False))
    entry_idx = np.flatnonzero(entries.to_numpy())

    exit_positions = np.zeros(n, dtype=bool)
    for i in entry_idx:
        target = i + hold_bars
        j = i + 1
        limit = min(target, n - 1)
        while j < limit:
            j += 1
        if j >= n:
            j = n - 1
        exit_positions[j] = True

    exits = pd.Series(exit_positions, index=df.index)

    return entries, exits