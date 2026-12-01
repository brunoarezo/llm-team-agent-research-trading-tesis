import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (5, 30, "int"),
    "n_lenta": (25, 80, "int"),
    "n_atr": (7, 30, "int"),
    "k_stop": (1.5, 5.0, "float"),
}


def indicators(df, n_rapida, n_lenta, n_atr, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ema_rapida = close.ewm(span=n_rapida, adjust=False).mean()
    ema_lenta = close.ewm(span=n_lenta, adjust=False).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_media_100 = atr.rolling(window=100, min_periods=100).mean()

    expansion_rango = atr > atr_media_100

    out = pd.DataFrame(index=df.index)
    out["ema_rapida"] = ema_rapida
    out["ema_lenta"] = ema_lenta
    out["atr"] = atr
    out["atr_media_100"] = atr_media_100
    out["expansion_rango"] = expansion_rango
    out["cruce_alcista"] = (ema_rapida > ema_lenta) & (
        ema_rapida.shift(1) <= ema_lenta.shift(1)
    )
    out["cruce_bajista"] = (ema_rapida < ema_lenta) & (
        ema_rapida.shift(1) >= ema_lenta.shift(1)
    )
    return out


def generate_signals(df, n_rapida, n_lenta, n_atr, k_stop):
    ind = indicators(df, n_rapida, n_lenta, n_atr, k_stop)
    close = df["close"]

    cruce_alcista = ind["cruce_alcista"].shift(1).fillna(False).astype(bool)
    cruce_bajista = ind["cruce_bajista"].shift(1).fillna(False).astype(bool)
    expansion_rango = ind["expansion_rango"].shift(1).fillna(False).astype(bool)
    atr_shift = ind["atr"].shift(1)

    entries = cruce_alcista & expansion_rango

    n = len(df)
    exits = pd.Series(False, index=df.index)

    precio_entrada = np.nan
    en_posicion = False

    close_vals = close.values
    entries_vals = entries.values
    cruce_bajista_vals = cruce_bajista.values
    atr_vals = atr_shift.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            stop_nivel = precio_entrada - k_stop * atr_vals[i] if not np.isnan(atr_vals[i]) else np.nan
            salida_cruce = cruce_bajista_vals[i]
            salida_stop = (not np.isnan(stop_nivel)) and (close_vals[i] < stop_nivel)
            if salida_cruce or salida_stop:
                exits_vals[i] = True
                en_posicion = False
                precio_entrada = np.nan

        if (not en_posicion) and entries_vals[i]:
            en_posicion = True
            precio_entrada = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits