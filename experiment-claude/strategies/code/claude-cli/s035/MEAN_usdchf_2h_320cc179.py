import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "pct_low": (5.0, 30.0, "float"),
    "n_media": (5, 40, "int"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, n_rango, pct_low, n_media, hold_bars):
    close = df["close"]
    low = df["low"]

    rolling_close = close.rolling(window=n_rango, min_periods=n_rango)

    percentil_bajo = rolling_close.apply(
        lambda x: np.percentile(x, pct_low), raw=True
    )

    rolling_low = low.rolling(window=n_rango, min_periods=n_rango)
    min_bajo = rolling_low.min()

    media_movil = close.rolling(window=n_media, min_periods=n_media).mean()

    rechazo = close - low

    out = pd.DataFrame(index=df.index)
    out["percentil_bajo"] = percentil_bajo
    out["min_rango"] = min_bajo
    out["media_movil"] = media_movil
    out["rechazo"] = rechazo
    out["close"] = close

    return out


def generate_signals(df, n_rango, pct_low, n_media, hold_bars):
    ind = indicators(df, n_rango, pct_low, n_media, hold_bars)

    close = df["close"]
    low = df["low"]

    cierre_bajo_percentil = close < ind["percentil_bajo"]
    rechazo_confirmado = close > low

    entries_raw = (cierre_bajo_percentil & rechazo_confirmado).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    media_movil = ind["media_movil"]

    for i in range(len(df)):
        if not en_posicion:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            supera_media = (
                not math.isnan(media_movil.iloc[i])
                and close.iloc[i] > media_movil.iloc[i]
            )
            if supera_media or barras_en_posicion >= hold_bars:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits