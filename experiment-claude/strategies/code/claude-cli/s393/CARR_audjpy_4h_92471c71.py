import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_tendencia": (40, 260, "int"),
    "vent_retroceso": (6, 30, "int"),
    "k_atr": (0.5, 2.0, "float"),
    "hold_max": (8, 50, "int"),
}


def indicators(df, vent_tendencia, vent_retroceso, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media_tendencia = close.rolling(vent_tendencia).mean()
    media_tendencia_prev = media_tendencia.shift(vent_tendencia // 2)

    tendencia_alcista = (close > media_tendencia) & (media_tendencia > media_tendencia_prev)

    max_retroceso = high.rolling(vent_retroceso).max()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(vent_retroceso).mean()

    nivel_retroceso = max_retroceso - k_atr * atr
    reanudacion = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["media_tendencia"] = media_tendencia
    out["media_tendencia_prev"] = media_tendencia_prev
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["max_retroceso"] = max_retroceso
    out["atr"] = atr
    out["nivel_retroceso"] = nivel_retroceso
    out["reanudacion"] = reanudacion.astype(float)

    return out


def generate_signals(df, vent_tendencia, vent_retroceso, k_atr, hold_max):
    ind = indicators(df, vent_tendencia, vent_retroceso, k_atr, hold_max)
    close = df["close"]
    open_ = df["open"]

    tendencia_alcista = ind["tendencia_alcista"] > 0.5
    retroceso = close < ind["nivel_retroceso"]
    reanudacion = close > open_

    entries_raw = tendencia_alcista & retroceso & reanudacion
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    objetivo = np.nan
    close_vals = close.values
    media_vals = ind["media_tendencia"].values
    max_retroceso_vals = ind["max_retroceso"].values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
                objetivo = max_retroceso_vals[i]
        else:
            bars_in_position += 1
            c = close_vals[i]
            media = media_vals[i]
            salida = False
            if not np.isnan(objetivo) and c > objetivo:
                salida = True
            elif not np.isnan(media) and c < media:
                salida = True
            elif bars_in_position >= hold_max:
                salida = True

            if salida:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
                objetivo = np.nan

    return entries, exits