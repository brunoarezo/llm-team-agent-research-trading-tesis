import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m_tendencia": (50, 300, "int"),
    "k_media_corta": (5, 30, "int"),
    "k_atr": (5, 30, "int"),
    "mult_atr": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df, m_tendencia, k_media_corta, k_atr, mult_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_tendencia = close.rolling(window=m_tendencia, min_periods=m_tendencia).mean()
    sma_corta = close.rolling(window=k_media_corta, min_periods=k_media_corta).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=k_atr, min_periods=k_atr).mean()

    umbral_entrada = sma_corta - mult_atr * atr
    distancia_retroceso = sma_corta - close

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["sma_corta"] = sma_corta
    out["atr"] = atr
    out["umbral_entrada"] = umbral_entrada
    out["distancia_retroceso"] = distancia_retroceso
    return out


def generate_signals(df, m_tendencia, k_media_corta, k_atr, mult_atr, hold_max):
    close = df["close"]
    ind = indicators(df, m_tendencia, k_media_corta, k_atr, mult_atr, hold_max)

    tendencia_intacta = close > ind["sma_tendencia"]
    retroceso_excesivo = close < ind["umbral_entrada"]

    entries_raw = tendencia_intacta & retroceso_excesivo
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    sma_corta_vals = ind["sma_corta"]
    close_vals = close

    for i in range(n):
        if not en_posicion:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            recupero_media = (
                not np.isnan(sma_corta_vals.iloc[i])
                and close_vals.iloc[i] >= sma_corta_vals.iloc[i]
            )
            tiempo_agotado = barras_en_posicion >= hold_max
            if recupero_media or tiempo_agotado:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits