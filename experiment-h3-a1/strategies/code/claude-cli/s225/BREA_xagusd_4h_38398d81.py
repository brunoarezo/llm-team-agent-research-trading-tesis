import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (10, 60, "int"),
    "m_salida": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, n_entrada, m_salida, hold_max):
    n_entrada = int(n_entrada)
    m_salida = int(m_salida)

    canal_alto_prev = df["high"].shift(1).rolling(window=n_entrada, min_periods=n_entrada).max()
    canal_bajo_prev = df["low"].shift(1).rolling(window=m_salida, min_periods=m_salida).min()

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto_prev
    out["canal_bajo_salida"] = canal_bajo_prev
    out["close"] = df["close"]
    return out


def generate_signals(df, n_entrada, m_salida, hold_max):
    n_entrada = int(n_entrada)
    m_salida = int(m_salida)
    hold_max = int(hold_max)

    ind = indicators(df, n_entrada, m_salida, hold_max)

    close = df["close"]
    canal_alto = ind["canal_alto_entrada"]
    canal_bajo = ind["canal_bajo_salida"]

    entradas_raw = (close > canal_alto) & canal_alto.notna()
    salidas_raw = (close < canal_bajo) & canal_bajo.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    barras_en_pos = 0

    entradas_arr = entradas_raw.to_numpy()
    salidas_arr = salidas_raw.to_numpy()
    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entradas_arr[i]:
                entries_arr[i] = True
                in_position = True
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if salidas_arr[i] or barras_en_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                barras_en_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits