import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_atr": (5, 30, "int"),
    "mult_rango": (1.2, 3.0, "float"),
    "ventana_tendencia": (10, 60, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, ventana_atr, mult_rango, ventana_tendencia, hold_max):
    rango = df["high"] - df["low"]
    atr_ref = rango.rolling(window=ventana_atr, min_periods=ventana_atr).mean()
    cierre_relativo = (df["close"] - df["low"]) / rango.replace(0, np.nan)
    media_tendencia = df["close"].rolling(window=ventana_tendencia, min_periods=ventana_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr_ref"] = atr_ref
    out["cierre_relativo"] = cierre_relativo
    out["media_tendencia"] = media_tendencia
    out["umbral_rango"] = mult_rango * atr_ref
    return out


def generate_signals(df, ventana_atr, mult_rango, ventana_tendencia, hold_max):
    ind = indicators(df, ventana_atr, mult_rango, ventana_tendencia, hold_max)

    rango_extremo = ind["rango"] > ind["umbral_rango"]
    cierre_mitad_alta = ind["cierre_relativo"] > 0.5
    filtro_tendencia = df["close"] > ind["media_tendencia"]

    senal_bruta = rango_extremo & cierre_mitad_alta & filtro_tendencia
    # La entrada se ejecuta en la apertura de la barra siguiente al evento
    entries = senal_bruta.shift(1).fillna(False).astype(bool)

    rango_normalizado = ind["rango"] < ind["atr_ref"]
    # La condición de normalización, evaluada sobre la última barra cerrada,
    # se traslada a la apertura de la barra siguiente, igual que la entrada
    salida_normalizacion = rango_normalizado.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if salida_normalizacion.iloc[i] or barras_en_pos >= hold_max:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
                continue

        if entries.iloc[i] and not en_posicion:
            en_posicion = True
            barras_en_pos = 0

    return entries, exits