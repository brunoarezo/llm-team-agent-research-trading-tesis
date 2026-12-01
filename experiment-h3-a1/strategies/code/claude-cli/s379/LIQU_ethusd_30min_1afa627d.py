import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_atr": (5, 30, "int"),
    "ventana_vol": (5, 40, "int"),
    "k_caida": (0.5, 4.0, "float"),
    "mult_vol": (0.8, 3.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, ventana_atr, ventana_vol, k_caida, mult_vol, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    r = close / open_ - 1.0

    rango = high - low
    atr = rango.rolling(window=int(ventana_atr), min_periods=int(ventana_atr)).mean()

    vol_media = volume.rolling(window=int(ventana_vol), min_periods=int(ventana_vol)).mean()

    umbral_caida = -k_caida * (atr / close)
    umbral_volumen = mult_vol * vol_media

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["atr"] = atr
    out["umbral_caida"] = umbral_caida
    out["volume"] = volume
    out["vol_media"] = vol_media
    out["umbral_volumen"] = umbral_volumen
    return out


def generate_signals(df, ventana_atr, ventana_vol, k_caida, mult_vol, hold_max):
    ind = indicators(df, ventana_atr, ventana_vol, k_caida, mult_vol, hold_max)

    cond_caida = ind["r"] < ind["umbral_caida"]
    cond_volumen = ind["volume"] > ind["umbral_volumen"]

    entries = (cond_caida & cond_volumen).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high = df["high"]
    close = df["close"]

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        entry_high = high.iloc[i]
        limite = min(i + int(hold_max), n - 1)
        salida_idx = limite  # por defecto, salida por tiempo máximo
        for j in range(i + 1, limite + 1):
            if close.iloc[j] > entry_high:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits