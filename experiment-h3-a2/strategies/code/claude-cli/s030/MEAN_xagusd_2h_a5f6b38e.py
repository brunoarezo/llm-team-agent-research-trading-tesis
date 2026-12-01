import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (10, 60, "int"),
    "k_entrada": (1.0, 3.5, "float"),
    "k_stop": (2.0, 5.0, "float"),
    "hold_max": (3, 30, "int"),
    "pos_min_rango": (0.05, 0.4, "float"),
}


def indicators(df, n_media, k_entrada, k_stop, hold_max, pos_min_rango):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(n_media, min_periods=n_media).mean()
    std = close.rolling(n_media, min_periods=n_media).std()

    std_seguro = std.replace(0, np.nan)
    dist_norm = (close - sma) / std_seguro

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    banda_inferior_entrada = sma - k_entrada * std
    banda_inferior_stop = sma - k_stop * std

    return pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "dist_norm": dist_norm,
            "pos_en_rango": pos_en_rango,
            "banda_inferior_entrada": banda_inferior_entrada,
            "banda_inferior_stop": banda_inferior_stop,
        },
        index=df.index,
    )


def generate_signals(df, n_media, k_entrada, k_stop, hold_max, pos_min_rango):
    ind = indicators(df, n_media, k_entrada, k_stop, hold_max, pos_min_rango)
    close = df["close"]
    n = len(df)

    cond_entrada = (close < ind["banda_inferior_entrada"]) & (
        ind["pos_en_rango"] > pos_min_rango
    )
    cond_entrada = cond_entrada.fillna(False)

    cond_stop = (close < ind["banda_inferior_stop"]).fillna(False)
    cond_recupera = (close >= ind["sma"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entrada_arr = cond_entrada.to_numpy()
    stop_arr = cond_stop.to_numpy()
    recupera_arr = cond_recupera.to_numpy()

    entries_arr = entries.to_numpy().copy()
    exits_arr = exits.to_numpy().copy()

    for i in range(n):
        if not en_posicion:
            if entrada_arr[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if recupera_arr[i] or stop_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits