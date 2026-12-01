import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 40, "int"),
    "k_rango": (1.3, 3.0, "float"),
    "tercio": (0.2, 0.45, "float"),
    "k_vol": (0.3, 0.9, "float"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, n_rango, k_rango, tercio, k_vol, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango = high - low
    media_rango = rango.rolling(n_rango).mean()

    posicion_close = (close - low) / rango.replace(0, np.nan)

    retorno = close - open_

    es_capitulacion = (
        (rango > k_rango * media_rango)
        & (posicion_close < tercio)
        & (retorno < 0)
    )

    rango_prev = rango.shift(1)
    volume_prev = volume.shift(1)
    ratio_volumen = volume / volume_prev.replace(0, np.nan)

    contraccion_tics = ratio_volumen < k_vol

    capitulacion_prev = es_capitulacion.shift(1).fillna(False).astype(bool)

    high_capitulacion = high.shift(1)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["media_rango"] = media_rango
    out["posicion_close"] = posicion_close
    out["retorno"] = retorno
    out["es_capitulacion"] = es_capitulacion.astype(float)
    out["ratio_volumen"] = ratio_volumen
    out["contraccion_tics"] = contraccion_tics.astype(float)
    out["capitulacion_prev"] = capitulacion_prev.astype(float)
    out["high_capitulacion"] = high_capitulacion
    return out


def generate_signals(df, n_rango, k_rango, tercio, k_vol, hold_max):
    ind = indicators(df, n_rango, k_rango, tercio, k_vol, hold_max)

    entries = (ind["capitulacion_prev"].astype(bool)) & (ind["contraccion_tics"].astype(bool))
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    high_objetivo = np.nan

    close = df["close"].values
    high_cap = ind["high_capitulacion"].values
    entries_arr = entries.values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida_por_objetivo = (not np.isnan(high_objetivo)) and (close[i] > high_objetivo)
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_objetivo or salida_por_tiempo:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                high_objetivo = np.nan
            continue

        if entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0
            high_objetivo = high_cap[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits