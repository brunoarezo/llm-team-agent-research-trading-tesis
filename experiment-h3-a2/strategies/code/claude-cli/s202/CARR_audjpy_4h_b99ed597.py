import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_bars": (5, 30, "int"),
    "rank_bars": (40, 200, "int"),
    "vol_pct": (0.2, 0.6, "float"),
    "trend_bars": (10, 80, "int"),
}


def indicators(df, vol_bars, rank_bars, vol_pct, trend_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    vol_realizada = log_ret.rolling(vol_bars).std()

    vol_umbral = vol_realizada.rolling(rank_bars).quantile(vol_pct)

    sma_trend = close.rolling(trend_bars).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_realizada"] = vol_realizada
    out["vol_umbral"] = vol_umbral
    out["sma_trend"] = sma_trend
    out["close"] = close
    return out


def generate_signals(df, vol_bars, rank_bars, vol_pct, trend_bars):
    ind = indicators(df, vol_bars, rank_bars, vol_pct, trend_bars)

    vol_baja = ind["vol_realizada"] < ind["vol_umbral"]
    vol_alta = ind["vol_realizada"] >= ind["vol_umbral"]
    sobre_media = ind["close"] > ind["sma_trend"]
    bajo_media = ind["close"] < ind["sma_trend"]

    valido = ind["vol_realizada"].notna() & ind["vol_umbral"].notna() & ind["sma_trend"].notna()

    entries = (vol_baja & sobre_media & valido).fillna(False)
    exits = ((vol_alta | bajo_media) & valido).fillna(False)

    return entries, exits