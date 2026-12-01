import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "semi_len": (12, 90, "int"),
    "entry_ratio": (0.52, 0.68, "float"),
    "exit_ratio": (0.35, 0.50, "float"),
    "smooth_len": (2, 12, "int"),
}


def _semivariance_ratio(returns, semi_len):
    pos = returns.where(returns > 0, 0.0)
    neg = returns.where(returns < 0, 0.0)

    pos_sq_mean = (pos ** 2).rolling(semi_len, min_periods=semi_len).mean()
    neg_sq_mean = (neg ** 2).rolling(semi_len, min_periods=semi_len).mean()

    U = np.sqrt(pos_sq_mean)
    D = np.sqrt(neg_sq_mean)

    denom = U + D
    ratio = pd.Series(np.where(denom > 0, U / denom.replace(0, np.nan), 0.5),
                       index=returns.index)
    ratio = ratio.fillna(0.5)
    return ratio


def indicators(df, semi_len, entry_ratio, exit_ratio, smooth_len):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    ratio_raw = _semivariance_ratio(log_ret, semi_len)
    ratio_smooth = ratio_raw.rolling(smooth_len, min_periods=smooth_len).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["up_semi_ratio_raw"] = ratio_raw
    out["up_semi_ratio_smooth"] = ratio_smooth
    return out


def generate_signals(df, semi_len, entry_ratio, exit_ratio, smooth_len):
    ind = indicators(df, semi_len, entry_ratio, exit_ratio, smooth_len)
    ratio = ind["up_semi_ratio_smooth"]

    entries = ratio > entry_ratio
    exits = ratio < exit_ratio

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits