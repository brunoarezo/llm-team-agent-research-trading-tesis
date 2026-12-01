import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (18, 23, "int"),
    "hora_salida": (5, 9, "int"),
    "atr_n": (3, 20, "int"),
    "med_n": (50, 200, "int"),
    "hold_max": (6, 14, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, hora_cierre, hora_salida, atr_n, med_n, hold_max):
    tr = _true_range(df)
    range_reciente = tr.rolling(atr_n, min_periods=atr_n).mean()
    # Mediana de las últimas med_n barras, usando solo datos ya cerrados
    # (shift(1) excluye la barra actual del cálculo de la mediana histórica)
    mediana_rango = range_reciente.shift(1).rolling(med_n, min_periods=med_n).median()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["range_reciente"] = range_reciente
    out["mediana_rango"] = mediana_rango
    out["hora"] = df.index.hour
    return out


def generate_signals(df, hora_cierre, hora_salida, atr_n, med_n, hold_max):
    ind = indicators(df, hora_cierre, hora_salida, atr_n, med_n, hold_max)

    hora = ind["hora"]
    es_hora_cierre = hora == (hora_cierre % 24)
    es_hora_salida = hora == (hora_salida % 24)

    rango_contraido = ind["range_reciente"] < ind["mediana_rango"]

    entries = es_hora_cierre & rango_contraido
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    salida_mask = es_hora_salida.fillna(False).to_numpy()

    en_posicion = False
    barras_en_posicion = 0
    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = entries.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_mask[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if entries_arr[i] and not en_posicion:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits