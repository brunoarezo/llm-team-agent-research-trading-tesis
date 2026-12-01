import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (3, 15, "int"),
    "mult": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (4, 24, "int"),
    "hora_fin": (2, 10, "int"),
}


def indicators(df, k, mult, atr_n, hold_max, hora_fin):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    ret_k = close / close.shift(k) - 1.0

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)
    ventana_libro_fino = ((hour < hora_fin) | (dow >= 5)).astype(float)

    # nivel de ruptura para la salida: máximo de las k barras PREVIAS (causal)
    nivel_ruptura = high.rolling(k, min_periods=k).max().shift(1)

    umbral_desplazamiento = -mult * atr / close

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret_k": ret_k,
            "close_pos": close_pos,
            "ventana_libro_fino": ventana_libro_fino,
            "umbral_desplazamiento": umbral_desplazamiento,
            "nivel_ruptura": nivel_ruptura,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, mult, atr_n, hold_max, hora_fin):
    ind = indicators(df, k, mult, atr_n, hold_max, hora_fin)

    close = df["close"]

    cond_a = ind["ret_k"] < ind["umbral_desplazamiento"]
    cond_b = ind["close_pos"] > 0.66
    cond_c = ind["ventana_libro_fino"] > 0.5

    validos = ind["atr"].notna() & ind["ret_k"].notna() & ind["close_pos"].notna()

    entradas_crudas = (cond_a & cond_b & cond_c & validos).to_numpy()

    n = len(df)
    close_arr = close.to_numpy()
    nivel_arr = ind["nivel_ruptura"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barra_entrada = -1

    for i in range(n):
        if not en_posicion:
            if entradas_crudas[i]:
                entries[i] = True
                en_posicion = True
                barra_entrada = i
        else:
            barras_en_posicion = i - barra_entrada
            nivel = nivel_arr[i]
            supera_maximo = (not np.isnan(nivel)) and (close_arr[i] > nivel)
            tiempo_agotado = barras_en_posicion >= hold_max
            if supera_maximo or tiempo_agotado:
                exits[i] = True
                en_posicion = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits