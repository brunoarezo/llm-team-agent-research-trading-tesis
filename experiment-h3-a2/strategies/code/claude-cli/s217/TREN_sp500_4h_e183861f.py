import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mom": (60, 220, "int"),
    "umbral_ret": (0.0, 0.06, "float"),
    "ma_conf": (20, 150, "int"),
    "n_vol": (10, 80, "int"),
}


def indicators(df, n_mom, umbral_ret, ma_conf, n_vol):
    close = df["close"]
    volume = df["volume"]

    ret_n = close / close.shift(n_mom) - 1.0
    sma_conf = close.rolling(ma_conf, min_periods=ma_conf).mean()
    vol_media = volume.rolling(n_vol, min_periods=n_vol).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["sma_conf"] = sma_conf
    out["vol_media"] = vol_media
    out["umbral_ret"] = umbral_ret
    return out


def generate_signals(df, n_mom, umbral_ret, ma_conf, n_vol):
    ind = indicators(df, n_mom, umbral_ret, ma_conf, n_vol)
    close = df["close"]
    volume = df["volume"]

    ret_n = ind["ret_n"]
    sma_conf = ind["sma_conf"]
    vol_media = ind["vol_media"]

    valid = ret_n.notna() & sma_conf.notna() & vol_media.notna()

    entries = valid & (ret_n > umbral_ret) & (close > sma_conf) & (volume > vol_media)
    exits = valid & ((ret_n <= 0.0) | (close < sma_conf))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits