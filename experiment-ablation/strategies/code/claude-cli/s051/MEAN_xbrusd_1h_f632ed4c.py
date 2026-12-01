import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (12, 20, "int"),
    "k": (2, 6, "int"),
    "z": (0.5, 2.5, "float"),
    "h": (3, 12, "int"),
    "atr_mult": (1.0, 3.5, "float"),
}

SESSIONS_LOOKBACK = 60
ATR_PERIOD = 20


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()


def indicators(df, entry_hour, k, z, h, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    hour_mask = pd.Series(df.index.hour == entry_hour, index=df.index)

    ret_k = close.pct_change(k)

    ret_at_hour = ret_k[hour_mask]
    std_at_hour = ret_at_hour.rolling(window=SESSIONS_LOOKBACK, min_periods=10).std().shift(1)
    ret_std_ref = std_at_hour.reindex(df.index).ffill()

    vol_at_hour = volume[hour_mask]
    vol_median_at_hour = vol_at_hour.rolling(window=SESSIONS_LOOKBACK, min_periods=10).median().shift(1)
    vol_median_ref = vol_median_at_hour.reindex(df.index).ffill()

    atr = _atr(df, ATR_PERIOD)

    daily_high = high.resample("1D").max()
    daily_low = low.resample("1D").min()
    prev_session_median = (daily_high.shift(1) + daily_low.shift(1)) / 2.0
    prev_session_median_ref = prev_session_median.reindex(df.index, method="ffill")

    out = pd.DataFrame(index=df.index)
    out["hour_mask"] = hour_mask.astype(int)
    out["ret_k"] = ret_k
    out["ret_std_ref"] = ret_std_ref
    out["vol_median_ref"] = vol_median_ref
    out["atr"] = atr
    out["prev_session_median_ref"] = prev_session_median_ref
    return out


def generate_signals(df, entry_hour, k, z, h, atr_mult):
    ind = indicators(df, entry_hour, k, z, h, atr_mult)
    close = df["close"]
    volume = df["volume"]

    hour_mask = ind["hour_mask"] == 1
    ret_k = ind["ret_k"]
    ret_std_ref = ind["ret_std_ref"]
    vol_median_ref = ind["vol_median_ref"]
    atr = ind["atr"]
    prev_session_median_ref = ind["prev_session_median_ref"]

    valid = ret_std_ref.notna() & vol_median_ref.notna() & ret_k.notna()

    entries = hour_mask & valid & (ret_k < -z * ret_std_ref) & (volume > vol_median_ref)
    entries = entries.fillna(False)

    time_exit = entries.shift(h, fill_value=False)

    entry_price = close.where(entries).ffill()
    has_open_ref = entries.cumsum() > 0

    recovery_exit = has_open_ref & (close >= prev_session_median_ref)

    stop_level = entry_price - atr_mult * atr
    stop_exit = has_open_ref & (close < stop_level)

    exits = (time_exit | recovery_exit | stop_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits