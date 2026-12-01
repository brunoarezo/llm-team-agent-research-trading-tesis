import pandas as pd
import numpy as np

PARAM_SPACE = {
    "periodo_rango": (10, 40, "int"),
    "umbral_entrada": (0.80, 0.97, "float"),
    "umbral_salida": (0.30, 0.55, "float"),
    "periodo_confirmacion": (10, 30, "int"),
    "barras_max": (12, 40, "int"),
}


def indicators(df, periodo_rango, umbral_entrada, umbral_salida, periodo_confirmacion, barras_max):
    high_max = df["high"].rolling(periodo_rango).max()
    low_min = df["low"].rolling(periodo_rango).min()
    rango = high_max - low_min

    pos = (df["close"] - low_min) / rango.replace(0, np.nan)
    pos = pos.clip(lower=0.0, upper=1.0)

    close_ref = df["close"].shift(periodo_confirmacion)
    desplazamiento = df["close"] - close_ref

    out = pd.DataFrame(index=df.index)
    out["pos"] = pos
    out["high_max"] = high_max
    out["low_min"] = low_min
    out["rango"] = rango
    out["close_ref"] = close_ref
    out["desplazamiento"] = desplazamiento
    return out


def generate_signals(df, periodo_rango, umbral_entrada, umbral_salida, periodo_confirmacion, barras_max):
    ind = indicators(df, periodo_rango, umbral_entrada, umbral_salida, periodo_confirmacion, barras_max)

    pos = ind["pos"]
    desplazamiento = ind["desplazamiento"]

    condicion_entrada = (pos >= umbral_entrada) & (desplazamiento > 0)
    entries = condicion_entrada.fillna(False)

    condicion_salida_pos = pos <= umbral_salida

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    salida_pos_arr = condicion_salida_pos.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_pos_arr[i] or barras_en_posicion >= barras_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits