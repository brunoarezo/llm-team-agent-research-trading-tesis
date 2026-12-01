import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_rango": (12, 40, "int"),
    "umbral_compresion": (2.0, 4.0, "float"),
    "margen_atr": (0.1, 0.5, "float"),
    "atr_barras": (14, 30, "int"),
    "max_barras": (10, 30, "int"),
}


def _atr(df, atr_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_barras, min_periods=atr_barras).mean()
    return atr


def indicators(df, ventana_rango, umbral_compresion, margen_atr, atr_barras, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr = _atr(df, atr_barras)

    # Ventana previa: termina en la barra anterior (shift(1) antes de rolling)
    ventana_max = high.shift(1).rolling(window=ventana_rango, min_periods=ventana_rango).max()
    ventana_min = low.shift(1).rolling(window=ventana_rango, min_periods=ventana_rango).min()
    amplitud = ventana_max - ventana_min
    amplitud_atr = amplitud / atr

    nivel_ruptura = ventana_max
    umbral_ruptura = nivel_ruptura + margen_atr * atr

    media_50 = close.rolling(window=50, min_periods=50).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ventana_max"] = ventana_max
    out["ventana_min"] = ventana_min
    out["amplitud_atr"] = amplitud_atr
    out["umbral_ruptura"] = umbral_ruptura
    out["media_50"] = media_50
    out["nivel_ruptura"] = nivel_ruptura
    return out


def generate_signals(df, ventana_rango, umbral_compresion, margen_atr, atr_barras, max_barras):
    close = df["close"]
    ind = indicators(df, ventana_rango, umbral_compresion, margen_atr, atr_barras, max_barras)

    comprimido = ind["amplitud_atr"] < umbral_compresion
    ruptura = close > ind["umbral_ruptura"]
    tendencia_ok = close > ind["media_50"]

    entry_condition = (comprimido & ruptura & tendencia_ok).fillna(False)

    # Entrada en la apertura de la barra siguiente: la señal se desplaza una barra
    entries = entry_condition.shift(1).fillna(False).astype(bool)

    nivel_ruptura = ind["nivel_ruptura"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    bars_since_new_high = 0
    max_since_entry = -np.inf

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    nivel_arr = nivel_ruptura.to_numpy()

    for i in range(n):
        if in_position:
            if close_arr[i] > max_since_entry:
                max_since_entry = close_arr[i]
                bars_since_new_high = 0
            else:
                bars_since_new_high += 1

            nivel_actual = nivel_arr[entry_idx] if entry_idx >= 0 and not np.isnan(nivel_arr[entry_idx]) else np.nan
            salida_nivel = (not np.isnan(nivel_actual)) and (close_arr[i] < nivel_actual)
            salida_tiempo = bars_since_new_high >= max_barras

            if salida_nivel or salida_tiempo:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                bars_since_new_high = 0
                max_since_entry = -np.inf
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            max_since_entry = close_arr[i]
            bars_since_new_high = 0

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits