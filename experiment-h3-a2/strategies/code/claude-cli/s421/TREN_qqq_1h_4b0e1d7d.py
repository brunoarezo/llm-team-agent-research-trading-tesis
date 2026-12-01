import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (7, 60, "int"),
    "ma_len": (15, 200, "int"),
    "umbral_ext": (0.1, 2.0, "float"),
    "umbral_salida_ext": (-0.8, 0.5, "float"),
    "mom_lag": (3, 30, "int"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, atr_len, ma_len, umbral_ext, umbral_salida_ext, mom_lag):
    close = df["close"]

    atr = _atr(df, atr_len)
    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    ext = (close - ma) / atr.replace(0, np.nan)
    mom = close - close.shift(mom_lag)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma"] = ma
    out["ext"] = ext
    out["mom"] = mom
    return out


def generate_signals(df, atr_len, ma_len, umbral_ext, umbral_salida_ext, mom_lag):
    ind = indicators(df, atr_len, ma_len, umbral_ext, umbral_salida_ext, mom_lag)
    ext = ind["ext"]
    mom = ind["mom"]

    valid = ext.notna() & mom.notna()

    entries = valid & (ext > umbral_ext) & (mom > 0)
    exits = valid & ((ext < umbral_salida_ext) | (mom < 0))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits