import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k_extremo": (1.0, 4.0, "float"),
    "ma_n": (5, 60, "int"),
    "hold_bars": (5, 30, "int"),
}


def indicators(df, vol_n, k_extremo, ma_n, hold_bars):
    close = df["close"]

    ret = close.pct_change()
    vol = ret.rolling(vol_n).std()
    abs_ret = ret.abs()
    extremo_ratio = abs_ret / vol

    ma = close.rolling(ma_n).mean()
    sobre_ma = close - ma

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["abs_ret"] = abs_ret
    out["extremo_ratio"] = extremo_ratio
    out["ma"] = ma
    out["sobre_ma"] = sobre_ma
    out["k_extremo"] = k_extremo
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, vol_n, k_extremo, ma_n, hold_bars):
    close = df["close"]

    ret = close.pct_change()
    vol = ret.rolling(vol_n).std()
    ma = close.rolling(ma_n).mean()

    cierre_no_extremo = ret.abs() < (k_extremo * vol)
    sobre_media = close > ma

    entries = (cierre_no_extremo & sobre_media).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exits = pd.Series(False, index=df.index)

    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits