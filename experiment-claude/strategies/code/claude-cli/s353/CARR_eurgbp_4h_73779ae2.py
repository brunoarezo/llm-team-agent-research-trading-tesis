import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corta": (5, 20, "int"),
    "n_larga": (40, 90, "int"),
    "k_contrac": (0.5, 1.0, "float"),
    "n_canal": (15, 50, "int"),
    "hold_max": (20, 70, "int"),
}


def indicators(df, n_corta, n_larga, k_contrac, n_canal, hold_max):
    close = df["close"]
    returns = close.pct_change()

    vol_corta = returns.rolling(n_corta).std()
    vol_larga = returns.rolling(n_larga).std()

    canal_min = df["low"].rolling(n_canal).min().shift(1)

    calma = vol_corta < (k_contrac * vol_larga)
    sin_ruptura = close > canal_min

    out = pd.DataFrame(index=df.index)
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["canal_min"] = canal_min
    out["calma"] = calma.astype(float)
    out["sin_ruptura"] = sin_ruptura.astype(float)

    return out


def generate_signals(df, n_corta, n_larga, k_contrac, n_canal, hold_max):
    ind = indicators(df, n_corta, n_larga, k_contrac, n_canal, hold_max)

    vol_corta = ind["vol_corta"]
    vol_larga = ind["vol_larga"]
    canal_min = ind["canal_min"]

    calma = vol_corta < (k_contrac * vol_larga)
    sin_ruptura = df["close"] > canal_min
    condicion_entrada = calma & sin_ruptura

    valid = vol_corta.notna() & vol_larga.notna() & canal_min.notna()
    condicion_entrada = condicion_entrada & valid

    ruptura = (df["close"] < canal_min) & canal_min.notna()
    expansion_vol = (vol_corta > vol_larga) & vol_corta.notna() & vol_larga.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    cond_entrada_arr = condicion_entrada.to_numpy()
    ruptura_arr = ruptura.to_numpy()
    expansion_arr = expansion_vol.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            salida = ruptura_arr[i] or expansion_arr[i] or bars_held >= hold_max
            if salida:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if cond_entrada_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits