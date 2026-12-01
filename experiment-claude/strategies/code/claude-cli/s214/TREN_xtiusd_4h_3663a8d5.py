import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (8, 30, "int"),
    "ma_lenta": (30, 80, "int"),
    "vol_ratio": (0.5, 1.0, "float"),
    "take_atr": (0.3, 2.5, "float"),
    "atr_periodo": (7, 25, "int"),
}


def indicators(df, ma_rapida, ma_lenta, vol_ratio, take_atr, atr_periodo):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma_rapida = close.rolling(ma_rapida).mean()
    sma_lenta = close.rolling(ma_lenta).mean()

    vol_media = volume.rolling(ma_rapida).mean()
    vol_umbral = vol_media * vol_ratio

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo).mean()

    tendencia_alcista = sma_rapida > sma_lenta
    retroceso_somero = (close < sma_rapida) & (close > sma_lenta)
    actividad_baja = volume < vol_umbral

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["volumen"] = volume
    out["vol_media"] = vol_media
    out["vol_umbral"] = vol_umbral
    out["atr"] = atr
    out["tendencia_alcista"] = tendencia_alcista
    out["retroceso_somero"] = retroceso_somero
    out["actividad_baja"] = actividad_baja
    return out


def generate_signals(df, ma_rapida, ma_lenta, vol_ratio, take_atr, atr_periodo):
    ind = indicators(df, ma_rapida, ma_lenta, vol_ratio, take_atr, atr_periodo)
    close = df["close"]

    condicion_entrada = (
        ind["tendencia_alcista"]
        & ind["retroceso_somero"]
        & ind["actividad_baja"]
    )
    entries = condicion_entrada.fillna(False)

    tendencia_rota = ind["sma_rapida"] < ind["sma_lenta"]

    entry_price = close.where(entries).ffill()
    entry_atr = ind["atr"].where(entries).ffill()
    objetivo = ind["sma_rapida"] + take_atr * entry_atr

    take_profit = close > objetivo

    exits = (take_profit | tendencia_rota).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits