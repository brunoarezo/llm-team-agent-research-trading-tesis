import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_n": (20, 120, "int"),
    "ema_n": (10, 80, "int"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (1.0, 2.5, "float"),
}


def indicators(df, mom_n, ema_n, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    mom = log_ret.rolling(mom_n).sum()

    ema = close.ewm(span=ema_n, adjust=False).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    atr_avg = atr.rolling(500, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["ema"] = ema
    out["close_above_ema"] = close - ema
    out["atr"] = atr
    out["atr_avg"] = atr_avg
    out["atr_ratio"] = atr / atr_avg
    return out


def generate_signals(df, mom_n, ema_n, atr_n, atr_mult):
    ind = indicators(df, mom_n, ema_n, atr_n, atr_mult)

    mom_positive = ind["mom"] > 0
    above_ema = ind["close_above_ema"] > 0
    atr_calm = ind["atr_ratio"] <= atr_mult

    entries = mom_positive & above_ema & atr_calm
    entries = entries.fillna(False)

    mom_negative = ind["mom"] < 0
    below_ema = ind["close_above_ema"] < 0
    exits = mom_negative | below_ema
    exits = exits.fillna(False)

    return entries, exits