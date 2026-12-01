import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (5, 20, "int"),
    "n_largo": (20, 80, "int"),
    "ratio_compresion": (0.4, 0.95, "float"),
    "k_expansion": (1.2, 3.0, "float"),
    "hold_max": (5, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_corto, n_largo, ratio_compresion, k_expansion, hold_max):
    tr = _true_range(df)

    range_short = tr.rolling(n_corto, min_periods=n_corto).mean()
    range_long = tr.rolling(n_largo, min_periods=n_largo).mean()
    ratio = range_short / range_long

    sma_short = df["close"].rolling(n_corto, min_periods=n_corto).mean()
    vol_median_long = df["volume"].rolling(n_largo, min_periods=n_largo).median()

    expansion_threshold = k_expansion * range_long

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["range_short"] = range_short
    out["range_long"] = range_long
    out["ratio"] = ratio
    out["sma_short"] = sma_short
    out["vol_median_long"] = vol_median_long
    out["expansion_threshold"] = expansion_threshold
    return out


def generate_signals(df, n_corto, n_largo, ratio_compresion, k_expansion, hold_max):
    ind = indicators(df, n_corto, n_largo, ratio_compresion, k_expansion, hold_max)

    tr = ind["tr"]
    ratio = ind["ratio"]
    range_long = ind["range_long"]
    sma_short = ind["sma_short"]
    vol_median_long = ind["vol_median_long"]

    # Todas las condiciones de entrada se evalúan sobre barras YA CERRADAS
    # anteriores a la barra actual (shift(1), shift(2)): no usan la barra
    # actual, que es la que ejecuta la orden.
    ratio_prev1 = ratio.shift(1)
    ratio_prev2 = ratio.shift(2)
    close_prev1 = df["close"].shift(1)
    sma_short_prev1 = sma_short.shift(1)
    volume_prev1 = df["volume"].shift(1)
    vol_median_prev1 = vol_median_long.shift(1)

    cond_compresion_sostenida = (ratio_prev1 < ratio_compresion) & (ratio_prev2 < ratio_compresion)
    cond_mitad_superior = close_prev1 > sma_short_prev1
    cond_volumen_bajo = volume_prev1 < vol_median_prev1

    entry_signal = (cond_compresion_sostenida & cond_mitad_superior & cond_volumen_bajo).fillna(False)

    # Condición de salida por expansión: se evalúa sobre la barra actual ya
    # cerrada (la propia barra que confirma la expansión de rango).
    expansion_signal = (tr > (k_expansion * range_long)).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    entry_vals = entry_signal.to_numpy()
    expansion_vals = expansion_signal.to_numpy()
    n = len(df)

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if expansion_vals[i] or bars_since_entry >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0

    return entries, exits