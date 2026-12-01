import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_dist": (48, 500, "int"),
    "percentil_rango": (0.70, 0.97, "float"),
    "umbral_caida": (0.002, 0.020, "float"),
    "fraccion_retroceso": (0.3, 0.9, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, ventana_dist, percentil_rango, umbral_caida, fraccion_retroceso, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rng = (high - low) / close
    ret = close / open_ - 1.0

    # Cuantil del rango sobre la ventana reciente, SIN incluir la barra actual:
    # se calcula sobre rng desplazado una barra y luego se evalúa en la barra actual.
    rng_prev = rng.shift(1)
    q_rango = rng_prev.rolling(window=ventana_dist, min_periods=ventana_dist).quantile(percentil_rango)

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["ret"] = ret
    out["q_rango"] = q_rango
    out["umbral_caida"] = umbral_caida
    out["fraccion_retroceso"] = fraccion_retroceso
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, ventana_dist, percentil_rango, umbral_caida, fraccion_retroceso, hold_max):
    ind = indicators(df, ventana_dist, percentil_rango, umbral_caida, fraccion_retroceso, hold_max)

    rng = ind["rng"]
    ret = ind["ret"]
    q_rango = ind["q_rango"]

    low = df["low"]

    cond_rango = rng > q_rango
    cond_caida = ret < -umbral_caida
    entries = (cond_rango & cond_caida).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    low_vals = low.values
    high_vals = df["high"].values
    rng_abs = (high_vals - low_vals)

    for i in entry_idx:
        # objetivo: mínimo de la barra de entrada + fracción del rango de esa barra
        objetivo = low_vals[i] + fraccion_retroceso * rng_abs[i]
        limite = min(n - 1, i + int(hold_max))
        salida_idx = None
        for j in range(i + 1, limite + 1):
            if high_vals[j] >= objetivo:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        if salida_idx > i:
            exits.iloc[salida_idx] = True

    return entries, exits