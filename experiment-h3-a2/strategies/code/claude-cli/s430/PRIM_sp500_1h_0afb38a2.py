import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (15, 150, "int"),
    "hist_len": (500, 3500, "int"),
    "q_entrada": (0.2, 0.65, "float"),
    "q_salida": (0.65, 0.95, "float"),
    "media_len": (60, 450, "int"),
}


def _semivol(df, vol_len):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    neg_ret = log_ret.where(log_ret < 0, 0.0)
    semivol = neg_ret.rolling(window=vol_len, min_periods=vol_len).std()
    return semivol


def indicators(df, vol_len, hist_len, q_entrada, q_salida, media_len):
    semivol = _semivol(df, vol_len)

    q_entrada_thr = semivol.rolling(window=hist_len, min_periods=hist_len).quantile(q_entrada)
    q_salida_thr = semivol.rolling(window=hist_len, min_periods=hist_len).quantile(q_salida)

    sma = df["close"].rolling(window=media_len, min_periods=media_len).mean()

    out = pd.DataFrame(index=df.index)
    out["semivol"] = semivol
    out["q_entrada_thr"] = q_entrada_thr
    out["q_salida_thr"] = q_salida_thr
    out["sma"] = sma
    return out


def generate_signals(df, vol_len, hist_len, q_entrada, q_salida, media_len):
    ind = indicators(df, vol_len, hist_len, q_entrada, q_salida, media_len)

    semivol = ind["semivol"]
    q_entrada_thr = ind["q_entrada_thr"]
    q_salida_thr = ind["q_salida_thr"]
    sma = ind["sma"]
    close = df["close"]

    valid = semivol.notna() & q_entrada_thr.notna() & q_salida_thr.notna() & sma.notna()

    entries = (semivol < q_entrada_thr) & (close > sma) & valid
    exits = ((semivol > q_salida_thr) | (close < sma)) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits