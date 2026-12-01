import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (100, 300, "int"),
    "ma_corta": (10, 40, "int"),
    "w": (5, 30, "int"),
    "p_max": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_larga, ma_corta, w, p_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_larga = close.rolling(ma_larga).mean()
    sma_corta = close.rolling(ma_corta).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    max_w = high.rolling(w).max()
    retroceso = max_w - close

    estructura_alcista = (close > sma_larga) & (sma_corta > sma_larga)
    retroceso_somero = close < (ma_max_dummy := sma_corta)
    dentro_media_larga = close > sma_larga
    retroceso_bajo = retroceso < (p_max * atr)

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_corta"] = sma_corta
    out["atr"] = atr
    out["max_w"] = max_w
    out["retroceso"] = retroceso
    out["retroceso_limite"] = p_max * atr
    out["estructura_alcista"] = estructura_alcista
    out["retroceso_somero"] = retroceso_somero
    out["dentro_media_larga"] = dentro_media_larga
    out["retroceso_bajo"] = retroceso_bajo
    return out


def generate_signals(df, ma_larga, ma_corta, w, p_max, hold_max):
    ind = indicators(df, ma_larga, ma_corta, w, p_max, hold_max)
    close = df["close"]

    condicion_entrada = (
        ind["estructura_alcista"]
        & ind["retroceso_somero"]
        & ind["dentro_media_larga"]
        & ind["retroceso_bajo"]
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0

    cond_arr = condicion_entrada.to_numpy()
    close_arr = close.to_numpy()
    sma_corta_arr = ind["sma_corta"].to_numpy()

    for i in range(n):
        if not en_posicion:
            if cond_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salida_por_media = (
                not np.isnan(sma_corta_arr[i]) and close_arr[i] > sma_corta_arr[i]
            )
            salida_por_tiempo = barras_en_pos >= hold_max
            if salida_por_media or salida_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0

    return entries, exits