import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "look_bars": (300, 700, "int"),
    "vol_len": (20, 120, "int"),
    "sharpe_thr": (0.0, 1.2, "float"),
    "ma_len": (20, 300, "int"),
}


def indicators(df, look_bars, vol_len, sharpe_thr, ma_len):
    close = df["close"]

    mom = close / close.shift(look_bars) - 1

    log_ret = np.log(close / close.shift(1))
    bars_per_year = 6 * 365
    vol = log_ret.rolling(vol_len).std() * math.sqrt(bars_per_year)
    vol_safe = vol.replace(0.0, np.nan)
    mom_vol_ratio = mom / vol_safe

    ma = close.rolling(ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["vol"] = vol
    out["mom_vol_ratio"] = mom_vol_ratio
    out["ma"] = ma
    out["mom_shift"] = mom.shift(1)
    out["ratio_shift"] = mom_vol_ratio.shift(1)
    out["close_shift"] = close.shift(1)
    out["ma_shift"] = ma.shift(1)
    return out


def generate_signals(df, look_bars, vol_len, sharpe_thr, ma_len):
    ind = indicators(df, look_bars, vol_len, sharpe_thr, ma_len)

    mom_shift = ind["mom_shift"]
    ratio_shift = ind["ratio_shift"]
    close_shift = ind["close_shift"]
    ma_shift = ind["ma_shift"]

    entries = (mom_shift > 0) & (ratio_shift > sharpe_thr) & (close_shift > ma_shift)
    exits = (mom_shift <= 0) | (close_shift < ma_shift)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits