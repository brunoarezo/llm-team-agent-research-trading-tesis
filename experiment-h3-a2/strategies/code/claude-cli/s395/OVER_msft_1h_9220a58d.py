import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (120, 700, "int"),
}


def indicators(df, ma_len):
    ma = df["close"].rolling(ma_len).mean()
    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["above_ma"] = (df["close"] > ma).astype(float)
    return out


def generate_signals(df, ma_len):
    close = df["close"]
    ma = close.rolling(ma_len).mean()

    idx = df.index
    dates = idx.normalize() if hasattr(idx, "normalize") else pd.Series(idx).dt.normalize()
    date_arr = pd.Series(dates, index=idx)

    next_date = date_arr.shift(-1)
    is_last_of_day = (next_date != date_arr) & next_date.notna()

    prev_date = date_arr.shift(1)
    is_first_of_day = (prev_date != date_arr) & prev_date.notna()

    regime_ok = close > ma

    entries = is_last_of_day & regime_ok
    exits = is_first_of_day

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits