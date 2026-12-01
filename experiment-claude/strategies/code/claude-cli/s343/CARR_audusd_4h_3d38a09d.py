import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "hist_len": (60, 250, "int"),
    "pctl_vol": (0.1, 0.5, "float"),
    "ma_len": (50, 300, "int"),
    "exp_margin": (0.1, 0.4, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_len, hist_len, pctl_vol, ma_len, exp_margin):
    atr_len = int(atr_len)
    hist_len = int(hist_len)
    ma_len = int(ma_len)

    tr = _true_range(df)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    # percentil de referencia (pctl_vol) y percentil de expansión (pctl_vol + exp_margin),
    # ambos calculados sobre la distribución histórica del ATR en las ultimas hist_len barras,
    # usando solo datos ya cerrados (rolling con ventana que incluye la barra actual).
    low_thresh = atr.rolling(window=hist_len, min_periods=hist_len).quantile(pctl_vol)
    high_q = min(pctl_vol + exp_margin, 0.999)
    high_thresh = atr.rolling(window=hist_len, min_periods=hist_len).quantile(high_q)

    ma = df["close"].rolling(window=ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["low_thresh"] = low_thresh
    out["high_thresh"] = high_thresh
    out["ma"] = ma
    out["close"] = df["close"]
    return out


def generate_signals(df, atr_len, hist_len, pctl_vol, ma_len, exp_margin):
    ind = indicators(df, atr_len, hist_len, pctl_vol, ma_len, exp_margin)

    valid = ind["atr"].notna() & ind["low_thresh"].notna() & ind["high_thresh"].notna() & ind["ma"].notna()

    vol_comprimida = ind["atr"] <= ind["low_thresh"]
    sobre_media = ind["close"] > ind["ma"]
    entries = valid & vol_comprimida & sobre_media

    vol_expandida = ind["atr"] >= ind["high_thresh"]
    bajo_media = ind["close"] < ind["ma"]
    exits = valid & (vol_expandida | bajo_media)
    exits = exits.fillna(False)
    entries = entries.fillna(False)

    return entries, exits