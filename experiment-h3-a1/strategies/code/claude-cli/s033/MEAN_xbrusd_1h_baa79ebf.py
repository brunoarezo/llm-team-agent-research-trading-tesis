import pandas as pd

PARAM_SPACE = {
    "n_bb": (10, 40, "int"),
    "k_bb": (1.0, 3.0, "float"),
    "vol_factor": (0.5, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_bb, k_bb, vol_factor, hold_max):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    bb_mid = close.rolling(window=n_bb, min_periods=n_bb).mean()
    bb_std = close.rolling(window=n_bb, min_periods=n_bb).std(ddof=0)
    bb_lower = bb_mid - k_bb * bb_std

    vol_avg = volume.rolling(window=n_bb, min_periods=n_bb).mean()
    vol_prev = volume.shift(1)
    vol_threshold = vol_avg * vol_factor

    bearish = (close < open_).astype(float)
    bearish_prev = bearish.shift(1)
    bearish_streak2 = bearish + bearish_prev

    out = pd.DataFrame(index=df.index)
    out["bb_mid"] = bb_mid
    out["bb_std"] = bb_std
    out["bb_lower"] = bb_lower
    out["vol_avg"] = vol_avg
    out["vol_prev"] = vol_prev
    out["vol_threshold"] = vol_threshold
    out["bearish_streak2"] = bearish_streak2

    return out


def generate_signals(df, n_bb, k_bb, vol_factor, hold_max):
    ind = indicators(df, n_bb, k_bb, vol_factor, hold_max)

    close = df["close"]
    volume = df["volume"]

    below_band = close < ind["bb_lower"]
    two_bearish = ind["bearish_streak2"] >= 2.0
    vol_contracting = (volume < ind["vol_prev"]) & (volume < ind["vol_threshold"])

    entries = (below_band & two_bearish & vol_contracting).fillna(False).astype(bool)

    exit_by_mean = (close > ind["bb_mid"]).fillna(False)
    exit_by_time = entries.shift(hold_max, fill_value=False)

    exits = (exit_by_mean | exit_by_time).fillna(False).astype(bool)

    entries = entries.copy()
    exits = exits.copy()

    return entries, exits