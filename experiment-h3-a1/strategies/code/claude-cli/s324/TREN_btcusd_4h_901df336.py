import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (20, 100, "int"),
    "n_salida": (10, 60, "int"),
    "n_vol": (10, 60, "int"),
    "vol_mult": (0.8, 2.5, "float"),
    "atr_mult": (1.5, 6.0, "float"),
}


def indicators(df, n_entrada, n_salida, n_vol, vol_mult, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    canal_max_entrada = close.shift(1).rolling(n_entrada).max()
    canal_min_salida = close.shift(1).rolling(n_salida).min()

    vol_media = volume.shift(1).rolling(n_vol).mean()
    vol_ratio = volume / vol_media

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_vol).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max_entrada"] = canal_max_entrada
    out["canal_min_salida"] = canal_min_salida
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    return out


def generate_signals(df, n_entrada, n_salida, n_vol, vol_mult, atr_mult):
    close = df["close"]
    ind = indicators(df, n_entrada, n_salida, n_vol, vol_mult, atr_mult)

    canal_max_entrada = ind["canal_max_entrada"]
    canal_min_salida = ind["canal_min_salida"]
    vol_ratio = ind["vol_ratio"]
    atr = ind["atr"]

    entries = (close > canal_max_entrada) & (vol_ratio > vol_mult)
    entries = entries.fillna(False)

    salida_canal = close < canal_min_salida

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    max_desde_entrada = np.nan

    close_vals = close.values
    salida_canal_vals = salida_canal.values
    atr_vals = atr.values
    entries_vals = entries.values

    for i in range(n):
        if en_posicion:
            if close_vals[i] > max_desde_entrada or np.isnan(max_desde_entrada):
                max_desde_entrada = close_vals[i]

            atr_actual = atr_vals[i]
            salida_atr = False
            if not np.isnan(atr_actual):
                salida_atr = close_vals[i] < (max_desde_entrada - atr_mult * atr_actual)

            if bool(salida_canal_vals[i]) or salida_atr:
                exits.iloc[i] = True
                en_posicion = False
                max_desde_entrada = np.nan
        else:
            if entries_vals[i]:
                en_posicion = True
                max_desde_entrada = close_vals[i]

    return entries, exits