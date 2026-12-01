import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "pct_rango": (0.70, 0.95, "float"),
    "pos_cierre": (0.55, 0.85, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, lookback, pct_rango, pos_cierre, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = (high - low) / close

    rango_umbral = rango.rolling(lookback, min_periods=lookback).quantile(pct_rango)

    rango_medio = rango.rolling(lookback, min_periods=lookback).mean()

    denom = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / denom

    vol_decayendo = volume < volume.shift(1)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_umbral"] = rango_umbral
    out["rango_medio"] = rango_medio
    out["pos_en_rango"] = pos_en_rango
    out["volumen"] = volume
    out["volumen_prev"] = volume.shift(1)
    out["vol_decayendo"] = vol_decayendo.astype(float)

    return out


def generate_signals(df, lookback, pct_rango, pos_cierre, hold_max):
    ind = indicators(df, lookback, pct_rango, pos_cierre, hold_max)

    rango_extremo = ind["rango"] >= ind["rango_umbral"]
    cierre_fuerte = ind["pos_en_rango"] >= pos_cierre
    actividad_decae = ind["vol_decayendo"] == 1.0

    entries = rango_extremo & cierre_fuerte & actividad_decae
    entries = entries.fillna(False)

    salida_vol = ind["rango"] < ind["rango_medio"]
    salida_vol = salida_vol.fillna(False)

    exits = pd.Series(False, index=df.index)
    barras_abiertas = 0
    en_posicion = False

    entries_arr = entries.to_numpy()
    salida_vol_arr = salida_vol.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_abiertas += 1
            if salida_vol_arr[i] or barras_abiertas >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_abiertas = 0

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_abiertas = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits