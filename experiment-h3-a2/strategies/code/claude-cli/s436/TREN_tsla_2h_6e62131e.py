import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_lookback": (10, 40, "int"),
    "vol_lookback": (20, 80, "int"),
    "vol_quantile": (0.4, 0.7, "float"),
    "ema_exit": (5, 20, "int"),
}


def indicators(df, mom_lookback, vol_lookback, vol_quantile, ema_exit):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(vol_lookback).std()

    rv_quantile_threshold = rv.rolling(250).quantile(vol_quantile)

    mom = close - close.shift(mom_lookback)

    ema_exit_line = close.ewm(span=ema_exit, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = rv
    out["rv_quantile_threshold"] = rv_quantile_threshold
    out["momentum"] = mom
    out["ema_exit"] = ema_exit_line
    return out


def generate_signals(df, mom_lookback, vol_lookback, vol_quantile, ema_exit):
    close = df["close"]
    ind = indicators(df, mom_lookback, vol_lookback, vol_quantile, ema_exit)

    mom_up = ind["momentum"] > 0
    high_vol_regime = ind["realized_vol"] > ind["rv_quantile_threshold"]

    entries = mom_up & high_vol_regime
    entries = entries.fillna(False)

    mom_down = ind["momentum"] < 0
    below_ema = close < ind["ema_exit"]

    exits = (mom_down | below_ema).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits