import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (2, 8, "int"),
    "ma_n": (10, 50, "int"),
    "k_dev": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
    "frac_bajo": (0.15, 0.5, "float"),
}


def indicators(df, n_seq, ma_n, k_dev, hold_max, frac_bajo):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    ma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()
    banda_inferior = ma - k_dev * std

    cierre_debil = pos_en_rango <= frac_bajo
    racha_debil = cierre_debil.astype(int).rolling(n_seq).sum()

    out = pd.DataFrame(index=df.index)
    out["pos_en_rango"] = pos_en_rango
    out["ma"] = ma
    out["std"] = std
    out["banda_inferior"] = banda_inferior
    out["racha_debil"] = racha_debil
    return out


def generate_signals(df, n_seq, ma_n, k_dev, hold_max, frac_bajo):
    ind = indicators(df, n_seq, ma_n, k_dev, hold_max, frac_bajo)

    secuencia_completa = ind["racha_debil"] >= n_seq
    bajo_banda = df["close"] < ind["banda_inferior"]
    condicion_valida = ind["ma"].notna() & ind["banda_inferior"].notna()

    entradas_raw = (secuencia_completa & bajo_banda & condicion_valida).to_numpy()
    salida_ma = (df["close"] > ind["ma"]).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if entradas_raw[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if salida_ma[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits