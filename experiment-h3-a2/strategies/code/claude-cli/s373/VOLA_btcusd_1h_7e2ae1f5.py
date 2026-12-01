import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 80, "int"),
    "umbral_expansion": (1.5, 4.0, "float"),
    "umbral_contraccion": (0.5, 1.5, "float"),
    "atr_periodo": (7, 28, "int"),
    "max_barras": (4, 20, "int"),
}


def indicators(df, lookback, umbral_expansion, umbral_contraccion, atr_periodo, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    rango_rel = (high - low) / close

    mediana_rango = rango_rel.rolling(lookback, min_periods=lookback).median()

    # Barra de expansion extrema: la ANTERIOR a la actual (shift(1))
    rango_rel_prev = rango_rel.shift(1)
    mediana_prev = mediana_rango.shift(1)
    es_expansion_prev = rango_rel_prev > (umbral_expansion * mediana_prev)

    # True Range y ATR para el objetivo de salida
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    low_expansion_prev = low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["mediana_rango"] = mediana_rango
    out["rango_rel_prev"] = rango_rel_prev
    out["mediana_prev"] = mediana_prev
    out["es_expansion_prev"] = es_expansion_prev.astype(float)
    out["low_expansion_prev"] = low_expansion_prev
    out["atr"] = atr
    return out


def generate_signals(df, lookback, umbral_expansion, umbral_contraccion, atr_periodo, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, lookback, umbral_expansion, umbral_contraccion, atr_periodo, max_barras)

    rango_rel = ind["rango_rel"]
    mediana_rango = ind["mediana_rango"]

    # La barra ANTERIOR a la actual debe haber sido de expansion extrema
    expansion_fue_prev = ind["es_expansion_prev"] > 0.5

    # La barra actual (ya cerrada, la que confirma) debe estar contraida
    contraccion_actual = rango_rel < (umbral_contraccion * mediana_rango)

    # El close actual por encima del minimo de la barra de expansion (prev)
    close_sobre_min_expansion = close > ind["low_expansion_prev"]

    condicion_confirmacion = (
        expansion_fue_prev
        & contraccion_actual
        & close_sobre_min_expansion
        & mediana_rango.notna()
        & ind["mediana_prev"].notna()
    )

    # La entrada se abre en la barra SIGUIENTE a la confirmacion
    entries = condicion_confirmacion.shift(1).fillna(False)
    entries = entries.astype(bool)

    # --- Salidas ---
    atr = ind["atr"]

    exits = pd.Series(False, index=df.index)

    n = len(df)
    entry_idx = np.where(entries.values)[0]

    rango_rel_vals = rango_rel.values
    mediana_vals = mediana_rango.values
    close_vals = close.values
    atr_vals = atr.values

    for i in entry_idx:
        entry_price = close_vals[i]
        atr_entrada = atr_vals[i]
        if np.isnan(atr_entrada):
            continue
        objetivo = entry_price + 1.0 * atr_entrada

        limite = min(i + max_barras, n - 1)
        for j in range(i + 1, limite + 1):
            rango_expande_de_nuevo = (
                not np.isnan(mediana_vals[j])
                and rango_rel_vals[j] > (2.0 * mediana_vals[j])
            )
            alcanzo_objetivo = close_vals[j] >= objetivo
            tiempo_maximo = j == limite

            if rango_expande_de_nuevo or alcanzo_objetivo or tiempo_maximo:
                exits.iloc[j] = True
                break

    return entries, exits