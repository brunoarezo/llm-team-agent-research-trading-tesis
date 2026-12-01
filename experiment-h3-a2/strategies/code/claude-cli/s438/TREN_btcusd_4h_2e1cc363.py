import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_lookback": (40, 260, "int"),
    "exit_lookback": (10, 60, "int"),
    "vol_lookback": (20, 150, "int"),
    "vol_quantile": (0.30, 0.70, "float"),
}


def indicators(df, trend_lookback, exit_lookback, vol_lookback, vol_quantile):
    close = df["close"]

    ema_trend = close.ewm(span=trend_lookback, adjust=False).mean()
    ema_exit = close.ewm(span=exit_lookback, adjust=False).mean()

    slope_shift = max(int(trend_lookback // 4), 1)
    ema_trend_slope = ema_trend - ema_trend.shift(slope_shift)

    log_ret = np.log(close / close.shift(1))
    realized_var = log_ret.rolling(window=vol_lookback, min_periods=vol_lookback).var()

    min_hist = 2000
    vol_q = realized_var.expanding(min_periods=min_hist).quantile(vol_quantile)
    vol_q_exit = realized_var.expanding(min_periods=min_hist).quantile(
        min(vol_quantile + 0.20, 0.99)
    )

    out = pd.DataFrame(index=df.index)
    out["ema_trend"] = ema_trend
    out["ema_exit"] = ema_exit
    out["ema_trend_slope"] = ema_trend_slope
    out["realized_var"] = realized_var
    out["vol_quantile_entry"] = vol_q
    out["vol_quantile_exit"] = vol_q_exit
    return out


def generate_signals(df, trend_lookback, exit_lookback, vol_lookback, vol_quantile):
    ind = indicators(df, trend_lookback, exit_lookback, vol_lookback, vol_quantile)
    close = df["close"]

    trend_up = (close > ind["ema_trend"]) & (ind["ema_trend_slope"] > 0)
    vol_cheap = ind["realized_var"] < ind["vol_quantile_entry"]

    entries = trend_up & vol_cheap
    entries = entries.fillna(False)

    exit_trend = close < ind["ema_exit"]
    exit_vol = ind["realized_var"] > ind["vol_quantile_exit"]

    exits = exit_trend | exit_vol
    exits = exits.fillna(False)

    valid = ind["vol_quantile_entry"].notna() & ind["vol_quantile_exit"].notna()
    entries = entries & valid
    exits = exits & valid

    return entries, exits