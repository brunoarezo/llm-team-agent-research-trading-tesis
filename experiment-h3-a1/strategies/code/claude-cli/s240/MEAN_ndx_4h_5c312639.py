import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "sig_n": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "trend_n": (80, 250, "int"),
    "k_stop": (2.0, 5.0, "float"),
}


def indicators(df, ma_n, sig_n, k_sigma, trend_n, k_stop):
    close = df["close"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(sig_n, min_periods=sig_n).std()
    sigma_p = close * sigma

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    lower_band = ma - k_sigma * sigma_p
    stop_band = ma - k_stop * sigma_p
    deviation = (close - ma) / sigma_p.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sigma_p"] = sigma_p
    out["trend_ma"] = trend_ma
    out["lower_band"] = lower_band
    out["stop_band"] = stop_band
    out["deviation"] = deviation
    return out


def generate_signals(df, ma_n, sig_n, k_sigma, trend_n, k_stop):
    close = df["close"]
    ind = indicators(df, ma_n, sig_n, k_sigma, trend_n, k_stop)

    ma = ind["ma"]
    trend_ma = ind["trend_ma"]
    lower_band = ind["lower_band"]
    stop_band = ind["stop_band"]

    valid = ma.notna() & trend_ma.notna() & lower_band.notna()

    cond_deviation = close < lower_band
    cond_trend = close > trend_ma
    cond_falling = close < close.shift(1)

    entries = (cond_deviation & cond_trend & cond_falling & valid).fillna(False)

    exit_reversion = close >= ma
    exit_deepening = close < stop_band
    exits = (exit_reversion | exit_deepening).fillna(False) & valid

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits