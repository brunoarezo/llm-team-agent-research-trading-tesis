import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (18, 23, "int"),
    "ventana_horas": (3, 8, "int"),
    "retro_barras": (6, 30, "int"),
    "hold_barras": (4, 20, "int"),
}


def indicators(df, hora_inicio, ventana_horas, retro_barras, hold_barras):
    hour = df.index.hour
    weekday = df.index.dayofweek

    es_finde = pd.Series(weekday >= 5, index=df.index)
    en_ventana_nocturna = pd.Series(
        (hour >= hora_inicio) & (hour < hora_inicio + ventana_horas),
        index=df.index,
    )

    retorno_retro = df["close"] / df["close"].shift(retro_barras) - 1

    es_lunes_apertura = pd.Series((weekday == 0) & (hour >= 8), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["weekday"] = weekday
    out["es_finde"] = es_finde.astype(int)
    out["en_ventana_nocturna"] = en_ventana_nocturna.astype(int)
    out["retorno_retro"] = retorno_retro
    out["es_lunes_apertura"] = es_lunes_apertura.astype(int)
    return out


def generate_signals(df, hora_inicio, ventana_horas, retro_barras, hold_barras):
    ind = indicators(df, hora_inicio, ventana_horas, retro_barras, hold_barras)

    condicion_temporal = (ind["es_finde"] == 1) & (ind["en_ventana_nocturna"] == 1)
    condicion_retroceso = ind["retorno_retro"] < 0

    entries = (condicion_temporal & condicion_retroceso).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    es_lunes_apertura = ind["es_lunes_apertura"].to_numpy()

    for pos in entry_positions:
        salida_por_tiempo = pos + hold_barras

        salida_calendario = None
        for j in range(pos + 1, n):
            if es_lunes_apertura[j]:
                salida_calendario = j
                break

        if salida_calendario is not None:
            salida_pos = min(salida_por_tiempo, salida_calendario)
        else:
            salida_pos = salida_por_tiempo

        if salida_pos < n:
            exits.iloc[salida_pos] = True
        else:
            exits.iloc[-1] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits