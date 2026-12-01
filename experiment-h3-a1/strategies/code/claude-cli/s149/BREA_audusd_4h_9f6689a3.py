import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 50, "int"),
    "don_exit": (5, 25, "int"),
    "n_vol": (10, 50, "int"),
    "k_vol": (0.8, 2.5, "float"),
}


def indicators(df, don_n, don_exit, n_vol, k_vol):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    don_n = int(don_n)
    don_exit = int(don_exit)
    n_vol = int(n_vol)

    # Máximo de las don_n barras ANTERIORES (excluida la actual): shift(1) + rolling
    donchian_high_prev = high.rolling(don_n, min_periods=don_n).max().shift(1)

    # Mínimo de las don_exit barras ANTERIORES (excluida la actual), canal opuesto
    donchian_low_prev = low.rolling(don_exit, min_periods=don_exit).min().shift(1)

    # Media de volumen de tics sobre n_vol barras ANTERIORES (excluida la actual)
    vol_avg_prev = volume.rolling(n_vol, min_periods=n_vol).mean().shift(1)

    # Volumen relativo de la barra actual (ya cerrada) frente a su propia norma histórica
    vol_ratio = volume / vol_avg_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_prev"] = donchian_low_prev
    out["vol_avg_prev"] = vol_avg_prev
    out["vol_ratio"] = vol_ratio
    out["close"] = close

    return out


def generate_signals(df, don_n, don_exit, n_vol, k_vol):
    ind = indicators(df, don_n, don_exit, n_vol, k_vol)

    close = df["close"]

    breakout = close > ind["donchian_high_prev"]
    vol_confirm = ind["vol_ratio"] >= k_vol

    entries_raw = breakout & vol_confirm

    exit_raw = close < ind["donchian_low_prev"]

    entries_raw = entries_raw.fillna(False)
    exit_raw = exit_raw.fillna(False)

    # La barra de señal ya está cerrada; la entrada/salida se ejecuta en la
    # apertura de la barra siguiente, por lo que desplazamos la señal un
    # periodo hacia adelante en el tiempo (shift(1), nunca shift(-n)).
    entries = entries_raw.shift(1).fillna(False).astype(bool)
    exits = exit_raw.shift(1).fillna(False).astype(bool)

    return entries, exits