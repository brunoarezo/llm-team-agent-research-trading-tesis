import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (60, 200, "int"),
    "ma_corta": (5, 25, "int"),
    "pend_n": (5, 30, "int"),
    "vol_lookback": (10, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_larga, ma_corta, pend_n, vol_lookback, hold_max):
    ma_larga_val = df["close"].rolling(ma_larga).mean()
    ma_corta_val = df["close"].rolling(ma_corta).mean()

    ma_larga_pend = ma_larga_val - ma_larga_val.shift(pend_n)

    vol_mediana = df["volume"].rolling(vol_lookback).median()

    tendencia_alcista = (df["close"] > ma_larga_val) & (ma_larga_pend > 0)
    retroceso_somero = (df["close"] < ma_corta_val) & (df["close"] > ma_larga_val)
    volumen_bajo = df["volume"] < vol_mediana

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga_val
    out["ma_corta"] = ma_corta_val
    out["ma_larga_pend"] = ma_larga_pend
    out["vol_mediana"] = vol_mediana
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["retroceso_somero"] = retroceso_somero.astype(float)
    out["volumen_bajo"] = volumen_bajo.astype(float)
    return out


def generate_signals(df, ma_larga, ma_corta, pend_n, vol_lookback, hold_max):
    ind = indicators(df, ma_larga, ma_corta, pend_n, vol_lookback, hold_max)

    tendencia_alcista = ind["tendencia_alcista"] > 0
    retroceso_somero = ind["retroceso_somero"] > 0
    volumen_bajo = ind["volumen_bajo"] > 0

    entradas = tendencia_alcista & retroceso_somero & volumen_bajo
    entradas = entradas.fillna(False)

    close = df["close"]
    ma_corta_val = ind["ma_corta"]
    ma_larga_val = ind["ma_larga"]

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if entradas.iloc[i]:
                en_posicion = True
                barras_en_posicion = 0
            continue

        barras_en_posicion += 1

        c = close.iloc[i]
        mc = ma_corta_val.iloc[i]
        ml = ma_larga_val.iloc[i]

        salir = False

        if not pd.isna(mc) and c > mc:
            salir = True

        if not pd.isna(ml) and c < ml:
            salir = True

        if barras_en_posicion >= hold_max:
            salir = True

        if salir:
            salidas.iloc[i] = True
            en_posicion = False
            barras_en_posicion = 0
        elif entradas.iloc[i]:
            # ya en posición, no reabrir; la entrada se ignora efectivamente
            pass

    entradas = entradas & (~salidas)

    return entradas, salidas