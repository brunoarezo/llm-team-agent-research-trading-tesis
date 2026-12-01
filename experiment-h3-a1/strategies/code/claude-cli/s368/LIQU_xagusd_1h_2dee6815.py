import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mediana": (10, 60, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "umbral_cierre": (0.45, 0.8, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, n_mediana, k_rango, umbral_cierre, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    mediana_rango = rango.rolling(n_mediana, min_periods=n_mediana).median().shift(1)

    rango_relativo = rango / mediana_rango

    pos_cierre = (close - low) / rango.replace(0, np.nan)

    cierre_bajista = close < close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mediana_rango"] = mediana_rango
    out["rango_relativo"] = rango_relativo
    out["pos_cierre"] = pos_cierre
    out["cierre_bajista"] = cierre_bajista
    return out


def generate_signals(df, n_mediana, k_rango, umbral_cierre, hold_max):
    ind = indicators(df, n_mediana, k_rango, umbral_cierre, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    senal = (
        (ind["rango_relativo"] > k_rango)
        & (ind["pos_cierre"] > umbral_cierre)
        & ind["cierre_bajista"]
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    high_senal = np.nan
    low_senal = np.nan

    for i in range(n):
        if not en_posicion:
            if i > 0 and senal.iloc[i - 1]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_pos = 0
                high_senal = high.iloc[i - 1]
                low_senal = low.iloc[i - 1]
        else:
            barras_en_pos += 1
            salir = False

            if close.iloc[i] > high_senal:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif close.iloc[i] < low_senal:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False
                high_senal = np.nan
                low_senal = np.nan

    return entries, exits