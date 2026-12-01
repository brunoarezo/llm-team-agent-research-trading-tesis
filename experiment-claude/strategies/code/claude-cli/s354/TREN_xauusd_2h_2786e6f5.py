import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_n": (50, 200, "int"),
    "mom_m": (20, 120, "int"),
    "vol_window": (10, 40, "int"),
    "vol_lookback": (100, 400, "int"),
    "vol_pct": (50.0, 90.0, "float"),
}


def indicators(df, ema_n, mom_m, vol_window, vol_lookback, vol_pct):
    close = df["close"]

    ema = close.ewm(span=ema_n, adjust=False, min_periods=ema_n).mean()

    mom_return = close.pct_change(mom_m)

    ret = close.pct_change()
    rolling_std = ret.rolling(vol_window, min_periods=vol_window).std()

    vol_percentile_threshold = rolling_std.rolling(
        vol_lookback, min_periods=vol_lookback
    ).quantile(vol_pct / 100.0)

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["mom_return"] = mom_return
    out["rolling_std"] = rolling_std
    out["vol_percentile_threshold"] = vol_percentile_threshold
    out["close_above_ema"] = close > ema
    out["vol_below_threshold"] = rolling_std < vol_percentile_threshold

    return out


def generate_signals(df, ema_n, mom_m, vol_window, vol_lookback, vol_pct):
    ind = indicators(df, ema_n, mom_m, vol_window, vol_lookback, vol_pct)

    close_above_ema = ind["close_above_ema"]
    momentum_positive = ind["mom_return"] > 0
    vol_contained = ind["vol_below_threshold"]

    valid = (
        ind["ema"].notna()
        & ind["mom_return"].notna()
        & ind["rolling_std"].notna()
        & ind["vol_percentile_threshold"].notna()
    )

    entries = close_above_ema & momentum_positive & vol_contained & valid
    entries = entries.fillna(False)

    close_below_ema = ~close_above_ema
    momentum_negative = ind["mom_return"] < 0

    exits = (close_below_ema | momentum_negative) & valid
    exits = exits.fillna(False)

    return entries, exits