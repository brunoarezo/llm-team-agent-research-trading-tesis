import pandas as pd
import numpy as np

PARAM_SPACE = {
    "banda_n": (10, 40, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "rango_mult": (1.2, 3.0, "float"),
    "sma_estructura": (50, 200, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, banda_n, k_banda, rango_mult, sma_estructura, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Estadísticos de la banda calculados sobre las barras PREVIAS (shift(1)),
    # así la banda no se "adapta" a la propia barra de capitulación que
    # estamos evaluando (evita el efecto autorreferencial que impedía
    # disparar la señal).
    band_mean = close.rolling(banda_n).mean().shift(1)
    band_std = close.rolling(banda_n).std().shift(1)
    lower_band = band_mean - k_banda * band_std

    rango = high - low
    avg_rango = rango.rolling(50).mean().shift(1)

    sma_estructura_val = close.rolling(sma_estructura).mean()

    # SMA de la banda "actual" (incluye la barra en curso ya cerrada),
    # usada solo para la salida por reversión a la media.
    band_mean_actual = close.rolling(banda_n).mean()

    out = pd.DataFrame(index=df.index)
    out["band_mean"] = band_mean
    out["band_std"] = band_std
    out["lower_band"] = lower_band
    out["rango"] = rango
    out["avg_rango"] = avg_rango
    out["sma_estructura"] = sma_estructura_val
    out["band_mean_actual"] = band_mean_actual
    return out


def generate_signals(df, banda_n, k_banda, rango_mult, sma_estructura, hold_max):
    ind = indicators(df, banda_n, k_banda, rango_mult, sma_estructura, hold_max)
    close = df["close"]

    cond_capitulacion = close < ind["lower_band"]
    cond_rango = ind["rango"] > (rango_mult * ind["avg_rango"])
    cond_estructura = close > ind["sma_estructura"]

    entries_raw = (cond_capitulacion & cond_rango & cond_estructura).fillna(False)

    reversion = (close > ind["band_mean_actual"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entries_raw_vals = entries_raw.to_numpy()
    reversion_vals = reversion.to_numpy()

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if reversion_vals[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits