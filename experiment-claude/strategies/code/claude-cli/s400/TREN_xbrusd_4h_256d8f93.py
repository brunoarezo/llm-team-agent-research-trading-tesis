import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_rapida": (5, 50, "int"),
    "ma_lenta": (40, 220, "int"),
    "ventana_vol": (15, 150, "int"),
    "pct_vol": (0.5, 1.0, "float"),
}


def indicators(df, ma_rapida, ma_lenta, ventana_vol, pct_vol):
    close = df["close"]

    sma_rapida = close.rolling(ma_rapida).mean()
    sma_lenta = close.rolling(ma_lenta).mean()

    retornos = close.pct_change()
    vol_realizada = retornos.rolling(ventana_vol).std()

    # percentil expandido de la volatilidad realizada (solo datos pasados)
    vol_percentil_rank = vol_realizada.expanding(min_periods=ventana_vol).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    min_rapida = close.rolling(ma_rapida).min()

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["vol_realizada"] = vol_realizada
    out["vol_percentil_rank"] = vol_percentil_rank
    out["min_rapida"] = min_rapida
    return out


def generate_signals(df, ma_rapida, ma_lenta, ventana_vol, pct_vol):
    ind = indicators(df, ma_rapida, ma_lenta, ventana_vol, pct_vol)
    close = df["close"]

    sma_rapida = ind["sma_rapida"]
    sma_lenta = ind["sma_lenta"]
    vol_percentil_rank = ind["vol_percentil_rank"]
    min_rapida_prev = ind["min_rapida"].shift(1)

    cruce_arriba = (sma_rapida > sma_lenta) & (sma_rapida.shift(1) <= sma_lenta.shift(1))
    cruce_abajo = (sma_rapida < sma_lenta) & (sma_rapida.shift(1) >= sma_lenta.shift(1))

    filtro_vol = vol_percentil_rank <= pct_vol
    sobre_media_lenta = close > sma_lenta

    entries = cruce_arriba & sobre_media_lenta & filtro_vol

    salida_por_minimo = close < min_rapida_prev
    exits = cruce_abajo | salida_por_minimo

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits