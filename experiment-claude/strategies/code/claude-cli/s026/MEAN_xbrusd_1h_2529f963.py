import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 40, "int"),
    "rango_umbral": (1.5, 4.0, "float"),
    "cierre_cuantil": (0.10, 0.40, "float"),
    "stop_atr_mult": (0.1, 1.0, "float"),
    "max_barras": (3, 24, "int"),
}


def indicators(df, atr_period, rango_umbral, cierre_cuantil, stop_atr_mult, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    rango_barra = high - low
    rango_rel = rango_barra / atr

    denom = (high - low).replace(0, np.nan)
    cr = (close - low) / denom

    ret_barra = close - df["open"]

    mid_barra = (high + low) / 2.0
    stop_nivel = low - stop_atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rango_rel"] = rango_rel
    out["cierre_relativo"] = cr
    out["retorno_barra"] = ret_barra
    out["mid_barra"] = mid_barra
    out["stop_nivel"] = stop_nivel

    return out


def generate_signals(df, atr_period, rango_umbral, cierre_cuantil, stop_atr_mult, max_barras):
    ind = indicators(df, atr_period, rango_umbral, cierre_cuantil, stop_atr_mult, max_barras)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    n = len(df)

    rango_rel = ind["rango_rel"]
    cr = ind["cierre_relativo"]
    ret_barra = ind["retorno_barra"]

    señal_panico = (
        (rango_rel > rango_umbral)
        & (cr < cierre_cuantil)
        & (ret_barra < 0)
    )
    señal_panico = señal_panico.fillna(False)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    mid_vals = ind["mid_barra"].values
    stop_vals = ind["stop_nivel"].values
    señal_vals = señal_panico.values

    en_posicion = False
    objetivo = np.nan
    stop = np.nan
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = False

            if high_vals[i] >= objetivo:
                salir = True
            if low_vals[i] <= stop:
                salir = True
            if barras_en_posicion >= max_barras:
                salir = True

            if salir:
                exits[i] = True
                en_posicion = False
                objetivo = np.nan
                stop = np.nan
                barras_en_posicion = 0
            continue

        if i == 0:
            continue

        if señal_vals[i - 1] and not en_posicion:
            entries[i] = True
            en_posicion = True
            objetivo = mid_vals[i - 1]
            stop = stop_vals[i - 1]
            barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits