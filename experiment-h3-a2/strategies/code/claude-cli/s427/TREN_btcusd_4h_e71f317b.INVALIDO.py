import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ema_len": (20, 300, "int"),
    "drift_len": (10, 150, "int"),
    "drift_thresh": (0.05, 0.5, "float"),
    "exit_len": (5, 50, "int"),
}


def _activity_weighted_drift(close, volume, length):
    price_change = close.diff()
    signed_vol = np.sign(price_change) * volume
    signed_vol = signed_vol.fillna(0.0)

    num = signed_vol.rolling(window=length, min_periods=length).sum()
    den = volume.rolling(window=length, min_periods=length).sum()

    drift = num / den.replace(0.0, np.nan)
    return drift


def indicators(df, ema_len, drift_len, drift_thresh, exit_len):
    close = df["close"]
    volume = df["volume"]

    ema = close.ewm(span=ema_len, adjust=False, min_periods=ema_len).mean()
    drift_entry = _activity_weighted_drift(close, volume, drift_len)
    drift_exit = _activity_weighted_drift(close, volume, exit_len)

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["drift_entry"] = drift_entry
    out["drift_exit"] = drift_exit
    out["close_above_ema"] = close > ema
    return out


def generate_signals(df, ema_len, drift_len, drift_thresh, exit_len):
    ind = indicators(df, ema_len, drift_len, drift_thresh, exit_len)

    close = df["close"]
    ema = ind["ema"]
    drift_entry = ind["drift_entry"]
    drift_exit = ind["drift_exit"]

    valid_entry = drift_entry.notna() & ema.notna()
    valid_exit = drift_exit.notna() & ema.notna()

    entries = valid_entry & (close > ema) & (drift_entry > drift_thresh)

    exits = valid_exit & ((drift_exit < 0.0) | (close < ema))

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits