import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "k_exp": (1.2, 3.0, "float"),
    "n_pos": (5, 30, "int"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, atr_n, k_exp, n_pos, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    # ATR previo a la barra actual (no incluye la barra actual)
    atr = rango.rolling(atr_n).mean().shift(1)

    rango_prev = rango.shift(1)
    atr_prev = atr.shift(1)  # ATR medido antes de t-1
    volume_prev = volume.shift(1)

    expansion_prev = rango_prev >= (k_exp * atr_prev)
    rango_decreciendo = rango < rango_prev
    volumen_normalizando = volume < volume_prev

    min_pos = low.rolling(n_pos).min().shift(1)
    max_pos = high.rolling(n_pos).max().shift(1)
    rango_pos = (max_pos - min_pos).replace(0, np.nan)
    posicion_close = (close - min_pos) / rango_pos

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atr"] = atr
    out["rango_prev"] = rango_prev
    out["atr_prev"] = atr_prev
    out["volume_prev"] = volume_prev
    out["expansion_prev"] = expansion_prev.astype(float)
    out["rango_decreciendo"] = rango_decreciendo.astype(float)
    out["volumen_normalizando"] = volumen_normalizando.astype(float)
    out["min_pos"] = min_pos
    out["max_pos"] = max_pos
    out["posicion_close"] = posicion_close

    return out


def generate_signals(df, atr_n, k_exp, n_pos, hold_max):
    ind = indicators(df, atr_n, k_exp, n_pos, hold_max)

    tercio_inferior = ind["posicion_close"] <= (1.0 / 3.0)

    entry_cond = (
        ind["expansion_prev"].astype(bool)
        & ind["rango_decreciendo"].astype(bool)
        & ind["volumen_normalizando"].astype(bool)
        & tercio_inferior
    )
    entry_cond = entry_cond.fillna(False)

    valid = (
        ind["atr_prev"].notna()
        & ind["min_pos"].notna()
        & ind["max_pos"].notna()
        & ind["posicion_close"].notna()
    )
    entry_cond = entry_cond & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    rango = ind["rango"].to_numpy()
    atr = ind["atr"].to_numpy()
    min_pos_arr = ind["min_pos"].to_numpy()
    close_arr = df["close"].to_numpy()
    entry_arr = entry_cond.to_numpy()

    in_position = False
    bars_in_pos = 0
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            normalizado = (not np.isnan(atr[i])) and (rango[i] <= atr[i])
            cola_cortada = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)
            tiempo_agotado = bars_in_pos >= hold_max

            if normalizado or cola_cortada or tiempo_agotado:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                stop_level = np.nan
                continue

        if (not in_position) and entry_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_pos = 0
            stop_level = min_pos_arr[i]

    return entries, exits