import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (3, 9, "int"),
    "ancho_bloque": (2, 6, "int"),
    "umbral_rango": (1.0, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
    "ventana_mediana": (60, 200, "int"),
}


def indicators(df, hora_ini, ancho_bloque, umbral_rango, hold_bars, ventana_mediana):
    idx = df.index

    hora = idx.hour
    hora_fin = (hora_ini + ancho_bloque) % 24
    if hora_ini < hora_fin:
        en_bloque = (hora >= hora_ini) & (hora < hora_fin)
    else:
        en_bloque = (hora >= hora_ini) | (hora < hora_fin)
    en_bloque = pd.Series(en_bloque, index=idx)

    open_ = df["open"]
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    mediana_tr = true_range.rolling(ventana_mediana, min_periods=ventana_mediana).median()

    tr_prev = true_range.shift(1)
    mediana_tr_prev = mediana_tr.shift(1)
    ratio_rango = tr_prev / mediana_tr_prev.replace(0, np.nan)

    desplazamiento_adverso = (close.shift(1) < open_.shift(1)).astype(float)

    out = pd.DataFrame(index=idx)
    out["en_bloque"] = en_bloque.astype(float)
    out["true_range"] = true_range
    out["mediana_tr"] = mediana_tr
    out["ratio_rango_prev"] = ratio_rango
    out["desplazamiento_adverso_prev"] = desplazamiento_adverso
    out["open_signal_prev"] = open_.shift(1)
    return out


def generate_signals(df, hora_ini, ancho_bloque, umbral_rango, hold_bars, ventana_mediana):
    ind = indicators(df, hora_ini, ancho_bloque, umbral_rango, hold_bars, ventana_mediana)

    en_bloque = ind["en_bloque"] > 0.5
    ratio_valido = ind["ratio_rango_prev"].notna()
    condicion_impacto = ind["ratio_rango_prev"] > umbral_rango
    condicion_adversa = ind["desplazamiento_adverso_prev"] > 0.5

    entries = en_bloque & ratio_valido & condicion_impacto & condicion_adversa
    entries = entries.fillna(False)

    close = df["close"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries.values)[0]
    open_signal_prev = ind["open_signal_prev"].values
    en_bloque_vals = en_bloque.values
    close_vals = close.values

    for pos in entry_positions:
        nivel_apertura = open_signal_prev[pos]
        salida_pos = None
        limite = min(pos + hold_bars, n - 1)
        for j in range(pos + 1, limite + 1):
            if not en_bloque_vals[j]:
                salida_pos = j
                break
            if not math.isnan(nivel_apertura) and close_vals[j] >= nivel_apertura:
                salida_pos = j
                break
            if j == limite:
                salida_pos = j
                break
        if salida_pos is None:
            salida_pos = limite
        exits.iloc[salida_pos] = True

    return entries, exits