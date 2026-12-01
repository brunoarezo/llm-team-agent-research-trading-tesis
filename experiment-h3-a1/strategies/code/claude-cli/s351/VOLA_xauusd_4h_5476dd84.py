import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_short": (5, 20, "int"),
    "vol_long": (30, 100, "int"),
    "calm_mult": (0.5, 1.0, "float"),
    "persist": (3, 20, "int"),
}


def indicators(df, vol_short, vol_long, calm_mult, persist):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(vol_short).std()
    rv_long_mean = rv.rolling(vol_long).mean()
    ma_long = close.rolling(vol_long).mean()

    calm_threshold = calm_mult * rv_long_mean
    is_calm = rv < calm_threshold

    calm_streak = is_calm.astype(int).groupby(
        (~is_calm).cumsum()
    ).cumsum()

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_long_mean"] = rv_long_mean
    out["ma_long"] = ma_long
    out["calm_threshold"] = calm_threshold
    out["is_calm"] = is_calm
    out["calm_streak"] = calm_streak
    out["persist_ok"] = calm_streak >= persist

    return out


def generate_signals(df, vol_short, vol_long, calm_mult, persist):
    ind = indicators(df, vol_short, vol_long, calm_mult, persist)
    close = df["close"]

    persist_ok = ind["persist_ok"].shift(1)
    above_ma = (close > ind["ma_long"]).shift(1)

    entries = (persist_ok.fillna(False) & above_ma.fillna(False))

    calm_end = (~ind["is_calm"]).shift(1)
    below_ma = (close < ind["ma_long"]).shift(1)

    exits = (calm_end.fillna(False) | below_ma.fillna(False))

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits