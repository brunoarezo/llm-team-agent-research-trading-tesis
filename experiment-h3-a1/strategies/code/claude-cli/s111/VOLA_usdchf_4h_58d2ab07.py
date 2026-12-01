import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "percentil": (10.0, 40.0, "float"),
    "hold_bars": (3, 30, "int"),
    "k_expansion": (1.5, 4.0, "float"),
}


def indicators(df, n, percentil, hold_bars, k_expansion):
    rango = df["high"] - df["low"]

    rango_mean = rango.rolling(window=n, min_periods=n).mean()
    vol_mean = df["volume"].rolling(window=n, min_periods=n).mean()

    rango_percentil = rango.rolling(window=n, min_periods=n).quantile(
        percentil / 100.0
    )

    umbral_expansion = rango_mean * k_expansion

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_mean"] = rango_mean
    out["rango_percentil"] = rango_percentil
    out["vol_mean"] = vol_mean
    out["umbral_expansion"] = umbral_expansion
    return out


def generate_signals(df, n, percentil, hold_bars, k_expansion):
    ind = indicators(df, n, percentil, hold_bars, k_expansion)

    rango = df["high"] - df["low"]
    volumen = df["volume"]

    condicion_rango = rango < ind["rango_percentil"]
    condicion_volumen = volumen < ind["vol_mean"]

    señal_entrada_bruta = (condicion_rango & condicion_volumen).fillna(False)

    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    idx = df.index
    rango_vals = rango.values
    umbral_exp_vals = ind["umbral_expansion"].values
    señal_vals = señal_entrada_bruta.values

    for i in range(len(idx)):
        if not en_posicion:
            if señal_vals[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1

            expansion_rompe = (
                not np.isnan(umbral_exp_vals[i])
                and rango_vals[i] > umbral_exp_vals[i]
            )

            if barras_en_posicion >= hold_bars or expansion_rompe:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entradas, salidas