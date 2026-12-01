import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_tend": (30, 150, "int"),
    "ma_rapido": (5, 40, "int"),
    "retro_n": (2, 15, "int"),
    "slope_lookback": (3, 20, "int"),
}


def indicators(df, ma_tend, ma_rapido, retro_n, slope_lookback):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    sma_tend = close.rolling(window=ma_tend, min_periods=ma_tend).mean()
    sma_rapido = close.rolling(window=ma_rapido, min_periods=ma_rapido).mean()

    # Referencia de la SMA lenta 'slope_lookback' barras atrás (dato ya conocido)
    sma_tend_ref = sma_tend.shift(slope_lookback)

    # Tendencia alcista: precio por encima de la SMA lenta y esta creciendo
    tendencia_alcista = (close > sma_tend) & (sma_tend > sma_tend_ref)

    # Toque del retroceso: el low tocó o perforó la SMA rápida en una barra YA CERRADA
    # y anterior a la actual (shift(1) evita usar el low de la barra en curso).
    toco_media = (low <= sma_rapido).astype(float)
    retroceso_vigente = (
        toco_media.shift(1).rolling(window=retro_n, min_periods=1).max()
    )

    # Resolución del retroceso: el cierre actual supera el high de la barra anterior
    ruptura = (close > high.shift(1)).astype(float)

    out = pd.DataFrame(
        {
            "sma_tend": sma_tend,
            "sma_rapido": sma_rapido,
            "sma_tend_ref": sma_tend_ref,
            "tendencia_alcista": tendencia_alcista.astype(float),
            "toco_media": toco_media,
            "retroceso_vigente": retroceso_vigente,
            "ruptura": ruptura,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_tend, ma_rapido, retro_n, slope_lookback):
    ind = indicators(df, ma_tend, ma_rapido, retro_n, slope_lookback)

    tendencia_alcista = ind["tendencia_alcista"] > 0.5
    retroceso_vigente = ind["retroceso_vigente"] > 0.5
    ruptura = ind["ruptura"] > 0.5

    entries = (tendencia_alcista & retroceso_vigente & ruptura).fillna(False)

    close = df["close"]
    sma_tend = ind["sma_tend"]
    sma_rapido = ind["sma_rapido"]

    exits = ((close < sma_rapido) | (close < sma_tend)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits