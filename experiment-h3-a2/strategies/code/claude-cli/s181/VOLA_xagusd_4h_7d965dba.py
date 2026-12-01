import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 30, "int"),
    "m_percentil": (30, 150, "int"),
    "pct_compresion": (10.0, 40.0, "float"),
    "k_salida": (3, 20, "int"),
    "max_barras": (5, 60, "int"),
}


def indicators(df, n_rango, m_percentil, pct_compresion, k_salida, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n_rango, min_periods=n_rango).mean()

    percentil_bajo = atr.rolling(window=m_percentil, min_periods=m_percentil).quantile(
        pct_compresion / 100.0
    )

    compresion = atr < percentil_bajo

    max_n_prev = close.shift(1).rolling(window=n_rango, min_periods=n_rango).max()
    min_k_prev = close.shift(1).rolling(window=k_salida, min_periods=k_salida).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["percentil_bajo"] = percentil_bajo
    out["compresion"] = compresion.astype(float)
    out["max_n_prev"] = max_n_prev
    out["min_k_prev"] = min_k_prev

    return out


def generate_signals(df, n_rango, m_percentil, pct_compresion, k_salida, max_barras):
    ind = indicators(df, n_rango, m_percentil, pct_compresion, k_salida, max_barras)

    close = df["close"]

    entries = (ind["compresion"] > 0.5) & (close > ind["max_n_prev"])
    entries = entries.fillna(False)

    exit_por_minimo = close < ind["min_k_prev"]
    exit_por_minimo = exit_por_minimo.fillna(False)

    barras_en_posicion = pd.Series(0, index=df.index, dtype=int)
    en_pos = False
    contador = 0
    exit_por_tiempo = pd.Series(False, index=df.index)

    entries_arr = entries.to_numpy()
    exit_min_arr = exit_por_minimo.to_numpy()
    exit_tiempo_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_pos:
            contador += 1
            if exit_min_arr[i] or contador >= max_barras:
                exit_tiempo_arr[i] = True
                en_pos = False
                contador = 0
        if not en_pos and entries_arr[i]:
            en_pos = True
            contador = 0

    exits = pd.Series(exit_tiempo_arr, index=df.index) | exit_por_minimo
    exits = exits.fillna(False)

    return entries, exits