import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (15, 60, "int"),
    "pct_rango": (10.0, 40.0, "float"),
    "pct_salida": (60.0, 90.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, ventana, pct_rango, pct_salida, hold_bars):
    rango = df["high"] - df["low"]

    rango_pctile_entrada = rango.rolling(ventana).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) * 100.0 if len(x) > 1 else np.nan,
        raw=True,
    )

    rango_pctile_salida = rango.rolling(ventana).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) * 100.0 if len(x) > 1 else np.nan,
        raw=True,
    )

    volumen_mediana = df["volume"].rolling(ventana).median()

    rango_seguro = rango.replace(0, np.nan)
    posicion_cierre = (df["close"] - df["low"]) / rango_seguro

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_pctile_entrada"] = rango_pctile_entrada
    out["rango_pctile_salida"] = rango_pctile_salida
    out["volumen_mediana"] = volumen_mediana
    out["posicion_cierre"] = posicion_cierre
    return out


def generate_signals(df, ventana, pct_rango, pct_salida, hold_bars):
    ind = indicators(df, ventana, pct_rango, pct_salida, hold_bars)

    contraccion = ind["rango_pctile_entrada"] <= pct_rango
    volumen_bajo = df["volume"] < ind["volumen_mediana"]
    resolucion_alcista = ind["posicion_cierre"] > 0.5

    entries = (contraccion & volumen_bajo & resolucion_alcista).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    expansion = (ind["rango_pctile_salida"] >= pct_salida).fillna(False)

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        limite_tiempo = min(pos + hold_bars, n - 1)
        salida_pos = limite_tiempo

        if pos + 1 <= limite_tiempo:
            ventana_expansion = expansion.iloc[pos + 1: limite_tiempo + 1]
            expansion_idx = np.flatnonzero(ventana_expansion.to_numpy())
            if len(expansion_idx) > 0:
                salida_pos = pos + 1 + expansion_idx[0]

        exits.iloc[salida_pos] = True

    return entries, exits