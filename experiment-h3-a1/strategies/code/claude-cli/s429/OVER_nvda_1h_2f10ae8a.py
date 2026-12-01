import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pct": (0.1, 0.6, "float"),
    "range_bars": (5, 30, "int"),
    "vol_bars": (10, 80, "int"),
    "vol_pct": (0.5, 0.97, "float"),
}


def indicators(df, close_pct, range_bars, vol_bars, vol_pct):
    hour = df.index.hour

    last_hour = hour.max()
    first_hour = hour.min()

    is_last_hour = hour == last_hour
    is_first_hour = hour == first_hour

    weak_close = (df["close"] < df["open"]).astype(float)

    roll_high = df["high"].rolling(range_bars, min_periods=range_bars).max()
    roll_low = df["low"].rolling(range_bars, min_periods=range_bars).min()
    rng = (roll_high - roll_low).replace(0, np.nan)
    close_loc = (df["close"] - roll_low) / rng

    ret = np.log(df["close"] / df["close"].shift(1))
    realized_vol = ret.rolling(vol_bars, min_periods=vol_bars).std()
    vol_rank = realized_vol.rolling(vol_bars * 5, min_periods=vol_bars).rank(pct=True)

    out = pd.DataFrame(index=df.index)
    out["is_last_hour"] = is_last_hour
    out["is_first_hour"] = is_first_hour
    out["weak_close"] = weak_close
    out["close_loc"] = close_loc
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["close_pct_thresh"] = close_pct
    out["vol_pct_thresh"] = vol_pct
    return out


def generate_signals(df, close_pct, range_bars, vol_bars, vol_pct):
    ind = indicators(df, close_pct, range_bars, vol_bars, vol_pct)

    entries = (
        ind["is_last_hour"]
        & (ind["weak_close"] == 1.0)
        & (ind["close_loc"] < close_pct)
        & (ind["vol_rank"] < vol_pct)
    ).fillna(False)

    exits = ind["is_first_hour"].fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits