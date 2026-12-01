import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ancla_n": (100, 400, "int"),
    "corto_n": (10, 60, "int"),
    "k_desv": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ancla_n, corto_n, k_desv, hold_max):
    close = df["close"]

    sma_ancla = close.rolling(ancla_n).mean()
    sma_corto = close.rolling(corto_n).mean()

    ret_corto = close.pct_change()
    std_corto = ret_corto.rolling(corto_n).std()

    dist = (close - sma_corto) / (std_corto * close)

    carry_positivo = close > sma_ancla
    retroceso = dist < -k_desv

    out = pd.DataFrame(index=df.index)
    out["sma_ancla"] = sma_ancla
    out["sma_corto"] = sma_corto
    out["std_corto"] = std_corto
    out["dist_desv"] = dist
    out["carry_positivo"] = carry_positivo.astype(float)
    out["retroceso"] = retroceso.astype(float)

    return out


def generate_signals(df, ancla_n, corto_n, k_desv, hold_max):
    close = df["close"]

    ind = indicators(df, ancla_n, corto_n, k_desv, hold_max)

    carry_prev = ind["carry_positivo"].shift(1).fillna(0).astype(bool)
    close_prev = close.shift(1)
    sma_corto_prev = ind["sma_corto"].shift(1)
    std_corto_prev = ind["std_corto"].shift(1)

    dist_prev = (close_prev - sma_corto_prev) / (std_corto_prev * close_prev)
    retroceso_prev = dist_prev < -k_desv

    entry_signal = carry_prev & retroceso_prev
    recupero_signal = close_prev > sma_corto_prev

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entry_vals = entry_signal.fillna(False).to_numpy()
    recupero_vals = recupero_signal.fillna(False).to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if recupero_vals[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits