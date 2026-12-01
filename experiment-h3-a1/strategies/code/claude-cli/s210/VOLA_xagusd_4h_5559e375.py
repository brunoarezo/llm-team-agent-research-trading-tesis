import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "compresion_mult": (0.4, 1.0, "float"),
    "salida_n": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, donchian_n, compresion_mult, salida_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.rolling(donchian_n).max()
    donchian_low = low.rolling(donchian_n).min()
    donchian_width = donchian_high - donchian_low
    width_avg50 = donchian_width.rolling(50).mean()

    exit_low = low.rolling(salida_n).min()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["donchian_width"] = donchian_width
    out["width_avg50"] = width_avg50
    out["compresion_umbral"] = width_avg50 * compresion_mult
    out["comprimido"] = donchian_width < out["compresion_umbral"]
    out["exit_low"] = exit_low
    out["close"] = close

    return out


def generate_signals(df, donchian_n, compresion_mult, salida_n, hold_max):
    ind = indicators(df, donchian_n, compresion_mult, salida_n, hold_max)

    close = df["close"]

    donchian_high_prev = ind["donchian_high"].shift(1)
    comprimido_prev = ind["comprimido"].shift(1)

    ruptura = close > donchian_high_prev
    entries = (ruptura & comprimido_prev).fillna(False)

    exit_low_prev = ind["exit_low"].shift(1)
    salida_precio = (close < exit_low_prev).fillna(False)

    entries_idx = np.where(entries.values)[0]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    ptr_entries = 0

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if salida_precio.iloc[i] or barras_en_pos >= hold_max:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
                if entries.iloc[i]:
                    entries.iloc[i] = False
        else:
            if entries.iloc[i]:
                en_posicion = True
                barras_en_pos = 0

    return entries, exits