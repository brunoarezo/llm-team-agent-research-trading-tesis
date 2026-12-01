import numpy as np
import pandas as pd

PARAM_SPACE = {
    "slow_n": (120, 300, "int"),
    "vol_mult": (1.5, 3.0, "float"),
    "short_win": (4, 10, "int"),
    "long_win": (60, 180, "int"),
    "exhaust_n": (2, 6, "int"),
}


def indicators(df, slow_n, vol_mult, short_win, long_win, exhaust_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(slow_n, min_periods=slow_n).mean()

    log_ret = np.log(close / close.shift(1))

    sigma_short = log_ret.rolling(short_win, min_periods=short_win).std()
    sigma_long = log_ret.rolling(long_win, min_periods=long_win).std()

    vol_ratio = sigma_short / sigma_long

    cum_ret_exhaust = close.pct_change(exhaust_n)

    rng = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sigma_short"] = sigma_short
    out["sigma_long"] = sigma_long
    out["vol_ratio"] = vol_ratio
    out["cum_ret_exhaust"] = cum_ret_exhaust
    out["close_pos_in_range"] = close_pos_in_range
    out["regime_active"] = close > sma_slow

    return out


def generate_signals(df, slow_n, vol_mult, short_win, long_win, exhaust_n):
    ind = indicators(df, slow_n, vol_mult, short_win, long_win, exhaust_n)

    regime_active = ind["regime_active"]
    vol_purge = ind["vol_ratio"] > vol_mult
    seller_exhausted = (ind["cum_ret_exhaust"] < 0) & (ind["close_pos_in_range"] > 0.5)

    entries = regime_active & vol_purge & seller_exhausted
    entries = entries.fillna(False)

    vol_normalized = ind["vol_ratio"] < 1.0
    regime_broken = ~regime_active

    exits = (vol_normalized | regime_broken).fillna(False)

    return entries, exits