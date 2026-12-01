import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_comp": (4, 15, "int"),
    "n_ref": (30, 120, "int"),
    "pct_bajo": (10.0, 40.0, "float"),
    "mult": (1.3, 3.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_comp, n_ref, pct_bajo, mult, hold_max):
    n_comp = int(n_comp)
    n_ref = int(n_ref)
    hold_max = int(hold_max)

    rango_rel = (df["high"] - df["low"]) / df["close"]

    mediana_comp = rango_rel.rolling(n_comp, min_periods=n_comp).median()

    umbral_compresion = rango_rel.rolling(n_ref, min_periods=n_ref).quantile(
        pct_bajo / 100.0
    )

    en_compresion = mediana_comp < umbral_compresion

    expansion_bajista = (rango_rel > mult * mediana_comp) & (df["close"] < df["open"])

    señal_bruta = en_compresion.shift(1).fillna(False) & expansion_bajista

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["mediana_comp"] = mediana_comp
    out["umbral_compresion"] = umbral_compresion
    out["en_compresion"] = en_compresion.astype(float)
    out["expansion_bajista"] = expansion_bajista.astype(float)
    out["señal_bruta"] = señal_bruta.astype(float)

    return out


def generate_signals(df, n_comp, n_ref, pct_bajo, mult, hold_max):
    n_comp = int(n_comp)
    n_ref = int(n_ref)
    hold_max = int(hold_max)

    ind = indicators(df, n_comp, n_ref, pct_bajo, mult, hold_max)
    señal_bruta = ind["señal_bruta"].astype(bool)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    high_arr = df["high"].values
    close_arr = df["close"].values
    señal_arr = señal_bruta.values

    en_posicion = False
    barra_entrada = -1
    high_entrada = np.nan

    for i in range(n):
        if not en_posicion:
            if señal_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada = i
                high_entrada = high_arr[i]
        else:
            barras_transcurridas = i - barra_entrada
            supera_high = close_arr[i] > high_entrada
            timeout = barras_transcurridas >= hold_max
            if supera_high or timeout:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                high_entrada = np.nan

    return entries, exits