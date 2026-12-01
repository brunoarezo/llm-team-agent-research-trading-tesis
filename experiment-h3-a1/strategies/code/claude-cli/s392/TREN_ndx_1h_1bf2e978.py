import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (80, 260, "int"),
    "ventana_rapida": (10, 50, "int"),
    "persistencia_barras": (3, 15, "int"),
    "hold_max": (20, 100, "int"),
}


def indicators(df, ventana_larga, ventana_rapida, persistencia_barras, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_larga = close.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    sma_rapida = close.rolling(window=ventana_rapida, min_periods=ventana_rapida).mean()

    sobre_larga = (close > sma_larga).astype(int)
    racha_sobre_larga = sobre_larga.rolling(
        window=persistencia_barras, min_periods=persistencia_barras
    ).sum()

    mitad_rango = (high + low) / 2.0
    cierre_fuerte = close > mitad_rango

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_rapida"] = sma_rapida
    out["sobre_larga"] = sobre_larga
    out["racha_sobre_larga"] = racha_sobre_larga
    out["cierre_fuerte"] = cierre_fuerte
    out["mitad_rango"] = mitad_rango
    return out


def generate_signals(df, ventana_larga, ventana_rapida, persistencia_barras, hold_max):
    close = df["close"]
    ind = indicators(df, ventana_larga, ventana_rapida, persistencia_barras, hold_max)

    persistencia_ok = ind["racha_sobre_larga"] >= persistencia_barras
    señal_entrada_cruda = (
        (close > ind["sma_larga"]) & persistencia_ok & ind["cierre_fuerte"]
    )

    # Entrada en la barra siguiente a la confirmación.
    entries = señal_entrada_cruda.shift(1).fillna(False).astype(bool)

    # Salida por pérdida de la media rápida.
    salida_media_rapida = close < ind["sma_rapida"]
    salida_media_rapida = salida_media_rapida.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_vals = entries.values
    salida_vals = salida_media_rapida.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_vals[i] or barras_en_posicion >= hold_max:
                exits_vals[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entries_vals[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits