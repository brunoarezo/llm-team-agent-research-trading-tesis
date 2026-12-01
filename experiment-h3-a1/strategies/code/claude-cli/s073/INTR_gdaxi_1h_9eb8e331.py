import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (7, 11, "int"),
    "hora_salida": (10, 16, "int"),
    "hold_bars": (1, 6, "int"),
    "dia_inicio": (0, 3, "int"),
    "dia_fin": (2, 4, "int"),
}


def indicators(df, hora_entrada, hora_salida, hold_bars, dia_inicio, dia_fin):
    idx = df.index
    hora = pd.Series(idx.hour, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)

    dia_ini = min(dia_inicio, dia_fin)
    dia_end = max(dia_inicio, dia_fin)

    dia_permitido = ((dow >= dia_ini) & (dow <= dia_end)).astype(float)
    es_hora_entrada = (hora == hora_entrada).astype(float)
    es_hora_salida = (hora == hora_salida).astype(float)

    out = pd.DataFrame(index=idx)
    out["hora"] = hora.astype(float)
    out["dow"] = dow.astype(float)
    out["dia_permitido"] = dia_permitido
    out["es_hora_entrada"] = es_hora_entrada
    out["es_hora_salida"] = es_hora_salida
    return out


def generate_signals(df, hora_entrada, hora_salida, hold_bars, dia_inicio, dia_fin):
    ind = indicators(df, hora_entrada, hora_salida, hold_bars, dia_inicio, dia_fin)

    entries = (ind["dia_permitido"] > 0) & (ind["es_hora_entrada"] > 0)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.values)
    hora_vals = ind["hora"].values

    for pos in entry_positions:
        # salida por tiempo transcurrido (hold_bars) o por hora_salida, lo que ocurra antes
        limite_hold = pos + hold_bars
        salida_pos = None
        for j in range(pos + 1, min(limite_hold, n - 1) + 1):
            if j >= n:
                break
            if hora_vals[j] == hora_salida:
                salida_pos = j
                break
        if salida_pos is None:
            salida_pos = min(limite_hold, n - 1)
        exits.iloc[salida_pos] = True

    return entries, exits