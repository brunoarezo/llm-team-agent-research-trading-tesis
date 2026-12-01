import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_tendencia": (15, 100, "int"),
    "n_persistencia": (2, 8, "int"),
    "pendiente_lb": (3, 30, "int"),
    "gap_max": (0.01, 0.08, "float"),
}


def indicators(df, ma_tendencia, n_persistencia, pendiente_lb, gap_max):
    close = df["close"]
    open_ = df["open"]

    media = close.rolling(window=ma_tendencia, min_periods=ma_tendencia).mean()
    media_prev = media.shift(pendiente_lb)
    pendiente = media - media_prev

    sobre_media = (close > media).astype(float)
    persistencia_count = sobre_media.rolling(window=n_persistencia, min_periods=n_persistencia).sum()
    persistencia_ok = (persistencia_count >= n_persistencia).astype(float)

    close_prev = close.shift(1)
    gap_ret = (open_ - close_prev) / close_prev

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["pendiente"] = pendiente
    out["persistencia_count"] = persistencia_count
    out["gap_ret"] = gap_ret
    out["close_vs_media"] = close - media
    return out


def generate_signals(df, ma_tendencia, n_persistencia, pendiente_lb, gap_max):
    ind = indicators(df, ma_tendencia, n_persistencia, pendiente_lb, gap_max)

    media = ind["media"]
    pendiente = ind["pendiente"]
    persistencia_count = ind["persistencia_count"]
    gap_ret = ind["gap_ret"]
    close = df["close"]

    persistencia_ok = persistencia_count >= n_persistencia
    pendiente_ok = pendiente > 0
    gap_ok = gap_ret > -gap_max

    entries = persistencia_ok & pendiente_ok & gap_ok
    entries = entries.fillna(False)

    exits = (close < media) | (pendiente <= 0)
    exits = exits.fillna(False)

    return entries, exits