import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_window": (10, 60, "int"),
    "rango_mult": (1.3, 3.0, "float"),
    "pos_cierre": (0.5, 0.85, "float"),
    "tp_atr": (1.0, 4.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, rango_window, rango_mult, pos_cierre, tp_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    mediana_rango = rango.rolling(rango_window).median()
    rango_ratio = rango / mediana_rango

    pos_en_rango = (close - low) / rango.replace(0, np.nan)

    min_rolling = low.rolling(rango_window).min()
    barrido_minimo = (low <= min_rolling)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(rango_window).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mediana_rango"] = mediana_rango
    out["rango_ratio"] = rango_ratio
    out["pos_en_rango"] = pos_en_rango
    out["min_rolling"] = min_rolling
    out["barrido_minimo"] = barrido_minimo.astype(float)
    out["atr"] = atr
    return out


def generate_signals(df, rango_window, rango_mult, pos_cierre, tp_atr, hold_max):
    ind = indicators(df, rango_window, rango_mult, pos_cierre, tp_atr, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    señal_barra = (
        (ind["rango_ratio"] > rango_mult)
        & (ind["pos_en_rango"] > pos_cierre)
        & (ind["barrido_minimo"] > 0.5)
    )

    entries = señal_barra.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]

    low_vals = low.values
    close_vals = close.values
    atr_vals = ind["atr"].values

    for i in entry_idx:
        if i >= n:
            continue
        atr_entrada = atr_vals[i - 1] if i - 1 >= 0 else np.nan
        if np.isnan(atr_entrada):
            continue
        precio_entrada = close_vals[i]  # aproximación de la apertura de entrada
        stop_estructural = low_vals[i - 1] if i - 1 >= 0 else -np.inf
        objetivo = precio_entrada + tp_atr * atr_entrada

        limite = min(i + hold_max, n - 1)
        salida_idx = limite  # por defecto: salida por tiempo máximo

        for j in range(i, limite + 1):
            if close_vals[j] >= objetivo:
                salida_idx = j
                break
            if close_vals[j] < stop_estructural:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    return entries, exits