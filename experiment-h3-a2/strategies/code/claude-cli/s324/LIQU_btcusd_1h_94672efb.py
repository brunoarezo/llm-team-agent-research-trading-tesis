import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_inicio": (0, 12, "int"),
    "h_salida": (0, 12, "int"),
    "ma_regimen": (20, 100, "int"),
    "hold_max": (24, 96, "int"),
}


def indicators(df, h_inicio, h_salida, ma_regimen, hold_max):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    ma = df["close"].rolling(ma_regimen, min_periods=ma_regimen).mean()
    regimen_alcista = df["close"] > ma

    es_inicio_finde = (dow == 5) & (hour >= h_inicio)
    es_fin_finde = (dow == 0) & (hour >= h_salida)

    out = pd.DataFrame(index=idx)
    out["ma_regimen"] = ma
    out["regimen_alcista"] = regimen_alcista.astype(float)
    out["es_inicio_finde"] = es_inicio_finde.astype(float)
    out["es_fin_finde"] = es_fin_finde.astype(float)
    return out


def generate_signals(df, h_inicio, h_salida, ma_regimen, hold_max):
    ind = indicators(df, h_inicio, h_salida, ma_regimen, hold_max)

    entrada_candidata = (ind["es_inicio_finde"] > 0) & (ind["regimen_alcista"] > 0)
    salida_horario = ind["es_fin_finde"] > 0

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    entrada_arr = entrada_candidata.to_numpy()
    salida_arr = salida_horario.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_arr[i] or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entrada_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits