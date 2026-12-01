import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_vol": (20, 150, "int"),
    "k_sigma": (1.5, 4.0, "float"),
    "umbral_act": (1.0, 3.0, "float"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, ventana_vol, k_sigma, umbral_act, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1

    sigma = ret.rolling(ventana_vol).std().shift(1)

    vol_media = volume.rolling(ventana_vol).mean().shift(1)
    act = volume / vol_media

    rango = high - low
    umbral_tercio_inferior = low + 0.33 * rango

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["act"] = act
    out["umbral_tercio_inferior"] = umbral_tercio_inferior
    out["close"] = close
    return out


def generate_signals(df, ventana_vol, k_sigma, umbral_act, hold_bars):
    ind = indicators(df, ventana_vol, k_sigma, umbral_act, hold_bars)

    ret = ind["ret"]
    sigma = ind["sigma"]
    act = ind["act"]
    umbral_tercio_inferior = ind["umbral_tercio_inferior"]
    close = df["close"]

    cond_caida = ret <= -k_sigma * sigma
    cond_actividad = act >= umbral_act
    cond_capitulacion = umbral_tercio_inferior >= close

    entries = cond_caida & cond_actividad & cond_capitulacion
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()

    for i in entry_idx:
        precio_referencia = close_vals[i - 1] if i - 1 >= 0 else np.nan
        if np.isnan(precio_referencia):
            continue
        limite = min(i + hold_bars, n - 1)
        salida_idx = None
        for j in range(i + 1, limite + 1):
            if close_vals[j] >= precio_referencia:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        exits.iloc[salida_idx] = True

    return entries, exits