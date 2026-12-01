import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k_desv": (1.0, 3.5, "float"),
    "rango_pct": (0.55, 0.95, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, ma_n, k_desv, rango_pct, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    ret = close.pct_change()
    desv = ret.rolling(ma_n, min_periods=ma_n).std()

    banda_inferior = ma - k_desv * desv * close

    rango = high - low
    rango_umbral = rango.rolling(ma_n, min_periods=ma_n).quantile(rango_pct)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["desv"] = desv
    out["banda_inferior"] = banda_inferior
    out["rango"] = rango
    out["rango_umbral"] = rango_umbral
    return out


def generate_signals(df, ma_n, k_desv, rango_pct, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ma_n, k_desv, rango_pct, hold_max)

    close_prev = close.shift(1)
    low_prev = low.shift(1)
    banda_inferior_prev = ind["banda_inferior"].shift(1)
    rango_prev = ind["rango"].shift(1)
    rango_umbral_prev = ind["rango_umbral"].shift(1)

    desplazamiento_extremo = (close_prev < banda_inferior_prev) & (
        rango_prev > rango_umbral_prev
    )
    estabilizacion = (low >= low_prev) & (close > close_prev)

    entries = (desplazamiento_extremo & estabilizacion).fillna(False)

    cruce_media = close > ind["ma"]

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0
    stop_precio = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ind["ma"].to_numpy()
    low_arr = low.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida = False
            if not np.isnan(ma_arr[i]) and close_arr[i] > ma_arr[i]:
                salida = True
            if barras_en_posicion >= hold_max:
                salida = True
            if not np.isnan(stop_precio) and close_arr[i] < stop_precio:
                salida = True
            if salida:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                stop_precio = np.nan

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0
            stop_precio = low_arr[i]

    return entries, exits