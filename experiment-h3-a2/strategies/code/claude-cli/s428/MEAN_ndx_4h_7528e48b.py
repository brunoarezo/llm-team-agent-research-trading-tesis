import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tendencia_lookback": (80, 350, "int"),
    "vol_corta": (5, 20, "int"),
    "vol_ratio": (1.1, 2.5, "float"),
    "rev_lookback": (10, 50, "int"),
    "hold_barras": (3, 20, "int"),
}


def indicators(df, tendencia_lookback, vol_corta, vol_ratio, rev_lookback, hold_barras):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    sma_tendencia = close.rolling(tendencia_lookback).mean()

    vol_larga_ventana = vol_corta * 6
    vol_corta_serie = log_ret.rolling(vol_corta).std()
    vol_larga_serie = log_ret.rolling(vol_larga_ventana).std()
    vol_rel = vol_corta_serie / vol_larga_serie

    sma_rev = close.rolling(rev_lookback).mean()
    std_rev = log_ret.rolling(rev_lookback).std()
    dislocacion_z = (close - sma_rev) / (std_rev * sma_rev)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["vol_corta"] = vol_corta_serie
    out["vol_larga"] = vol_larga_serie
    out["vol_rel"] = vol_rel
    out["sma_rev"] = sma_rev
    out["std_rev"] = std_rev
    out["dislocacion_z"] = dislocacion_z

    return out


def generate_signals(df, tendencia_lookback, vol_corta, vol_ratio, rev_lookback, hold_barras):
    close = df["close"]
    ind = indicators(df, tendencia_lookback, vol_corta, vol_ratio, rev_lookback, hold_barras)

    regimen_alcista = close > ind["sma_tendencia"]
    desapalancamiento = ind["vol_rel"] >= vol_ratio
    dislocacion_baja = ind["dislocacion_z"] < -1.0

    condicion_entrada = regimen_alcista & desapalancamiento & dislocacion_baja
    condicion_entrada = condicion_entrada.fillna(False)

    normalizado = close > ind["sma_rev"]
    normalizado = normalizado.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    cond_arr = condicion_entrada.values
    norm_arr = normalizado.values

    for i in range(n):
        if not en_posicion:
            if cond_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if norm_arr[i] or barras_en_posicion >= hold_barras:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits