import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_compresion": (4, 30, "int"),
    "compresion_mult": (0.4, 1.0, "float"),
    "vol_mult": (0.8, 2.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_compresion, compresion_mult, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango de las n_compresion barras previas (excluye la barra actual)
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    rango_max = prev_high.rolling(n_compresion).max()
    rango_min = prev_low.rolling(n_compresion).min()
    rango_n = rango_max - rango_min

    # Mediana de rango_n sobre las ultimas 120 barras (excluyendo la actual,
    # usando el valor de rango_n ya shiftado implicitamente porque rango_n
    # en t solo usa datos hasta t-1)
    mediana_rango = rango_n.rolling(120).median()

    umbral_compresion = compresion_mult * mediana_rango
    en_compresion = rango_n <= umbral_compresion

    # Punto medio del rango comprimido (usado para salida)
    punto_medio = (rango_max + rango_min) / 2.0

    # Volumen: media movil de 20 barras del volumen (excluyendo la barra actual)
    vol_ma20 = volume.shift(1).rolling(20).mean()
    vol_expandido = volume >= (vol_mult * vol_ma20)

    # Ruptura: cierre actual por encima del maximo de las n_compresion barras previas
    ruptura_alcista = close > rango_max

    out = pd.DataFrame(index=df.index)
    out["rango_n"] = rango_n
    out["mediana_rango"] = mediana_rango
    out["umbral_compresion"] = umbral_compresion
    out["en_compresion"] = en_compresion.astype(float)
    out["punto_medio"] = punto_medio
    out["vol_ma20"] = vol_ma20
    out["vol_expandido"] = vol_expandido.astype(float)
    out["ruptura_alcista"] = ruptura_alcista.astype(float)
    out["rango_max_prev"] = rango_max
    out["rango_min_prev"] = rango_min

    return out


def generate_signals(df, n_compresion, compresion_mult, vol_mult, hold_bars):
    ind = indicators(df, n_compresion, compresion_mult, vol_mult, hold_bars)
    close = df["close"]

    en_compresion = ind["en_compresion"] > 0.5
    vol_expandido = ind["vol_expandido"] > 0.5
    ruptura_alcista = ind["ruptura_alcista"] > 0.5
    punto_medio = ind["punto_medio"]

    # La condicion de compresion debe cumplirse en la barra previa a la ruptura
    # (el rango se formo antes de que ocurriera la ruptura actual)
    compresion_previa = en_compresion.shift(1).fillna(False).astype(bool)

    entries_raw = ruptura_alcista & vol_expandido & compresion_previa

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    midpoint_at_entry = np.nan

    entries_raw_vals = entries_raw.values
    close_vals = close.values
    midpoint_vals = punto_medio.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                midpoint_at_entry = midpoint_vals[i]
        else:
            bars_held = i - entry_idx
            fallo_ruptura = (not np.isnan(midpoint_at_entry)) and (close_vals[i] < midpoint_at_entry)
            tiempo_cumplido = bars_held >= hold_bars
            if fallo_ruptura or tiempo_cumplido:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                midpoint_at_entry = np.nan

    return entries, exits