import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (30, 150, "int"),
    "pullback_n": (3, 20, "int"),
    "pullback_max": (0.005, 0.05, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_largo, pullback_n, pullback_max, hold_max):
    sma = df["close"].rolling(ma_largo, min_periods=ma_largo).mean()
    rolling_high = df["close"].rolling(pullback_n, min_periods=pullback_n).max()
    ancla_baja = sma * (1 - pullback_max)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma
    out["rolling_high_pullback"] = rolling_high
    out["ancla_baja"] = ancla_baja
    out["dist_a_sma"] = df["close"] - sma
    out["dist_a_high"] = df["close"] - rolling_high
    return out


def generate_signals(df, ma_largo, pullback_n, pullback_max, hold_max):
    ind = indicators(df, ma_largo, pullback_n, pullback_max, hold_max)
    sma = ind["sma_largo"]
    rolling_high = ind["rolling_high_pullback"]
    ancla_baja = ind["ancla_baja"]

    tendencia_alcista = df["close"] > sma
    retroceso_somero = (df["close"] < rolling_high) & (df["close"] > ancla_baja)
    barra_alcista = df["close"] > df["open"]

    entries = tendencia_alcista & retroceso_somero & barra_alcista
    entries = entries.fillna(False)

    perdida_ancla = df["close"] < sma
    perdida_ancla = perdida_ancla.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    perdida_arr = perdida_ancla.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if perdida_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits