import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (48, 300, "int"),
    "hist_len": (500, 4000, "int"),
    "q_entrada": (0.3, 0.6, "float"),
    "q_salida": (0.7, 0.95, "float"),
    "media_len": (100, 1000, "int"),
}


def indicators(df, vol_len, hist_len, q_entrada, q_salida, media_len):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    real_vol = log_ret.rolling(window=vol_len, min_periods=vol_len).std()

    q_entrada_th = real_vol.rolling(window=hist_len, min_periods=hist_len).quantile(q_entrada)
    q_salida_th = real_vol.rolling(window=hist_len, min_periods=hist_len).quantile(q_salida)

    sma = close.rolling(window=media_len, min_periods=media_len).mean()

    out = pd.DataFrame(index=df.index)
    out["real_vol"] = real_vol
    out["q_entrada_th"] = q_entrada_th
    out["q_salida_th"] = q_salida_th
    out["sma"] = sma
    out["close"] = close

    return out


def generate_signals(df, vol_len, hist_len, q_entrada, q_salida, media_len):
    ind = indicators(df, vol_len, hist_len, q_entrada, q_salida, media_len)

    real_vol = ind["real_vol"]
    q_entrada_th = ind["q_entrada_th"]
    q_salida_th = ind["q_salida_th"]
    sma = ind["sma"]
    close = ind["close"]

    valid = real_vol.notna() & q_entrada_th.notna() & q_salida_th.notna() & sma.notna()

    entries = valid & (real_vol < q_entrada_th) & (close > sma)
    exits = valid & ((real_vol > q_salida_th) | (close < sma))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits