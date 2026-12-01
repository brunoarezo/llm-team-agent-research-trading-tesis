import pandas as pd
import numpy as np


PARAM_SPACE = {
    "sma_period": (15, 45, "int"),
    "atr_period": (10, 30, "int"),
    "d": (0.2, 1.8, "float"),
    "h": (2, 10, "int"),
    "window_days": (1, 5, "int"),
}


def _in_window_mask(df, window_days):
    idx = df.index
    one_day = np.timedelta64(1, "D")

    dates_d = idx.normalize().values.astype("datetime64[D]")
    month_start_d = idx.to_period("M").to_timestamp(how="start").values.astype("datetime64[D]")
    month_end_d = idx.to_period("M").to_timestamp(how="end").normalize().values.astype("datetime64[D]")

    bdays_since_start = np.busday_count(month_start_d, dates_d + one_day)
    bdays_until_end = np.busday_count(dates_d, month_end_d + one_day)

    return bdays_since_start, bdays_until_end


def indicators(df, sma_period, atr_period, d, h, window_days):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_period, min_periods=sma_period).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    desv = (close - sma) / atr.replace(0, np.nan)

    bdays_since_start, bdays_until_end = _in_window_mask(df, window_days)
    in_window = (bdays_since_start <= window_days) | (bdays_until_end <= window_days)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["desv"] = desv
    out["bdays_since_start"] = bdays_since_start
    out["bdays_until_end"] = bdays_until_end
    out["in_window"] = in_window.astype(float)
    return out


def generate_signals(df, sma_period, atr_period, d, h, window_days):
    ind = indicators(df, sma_period, atr_period, d, h, window_days)
    close = df["close"]
    sma = ind["sma"]
    desv = ind["desv"]
    in_window = ind["in_window"] > 0.5

    raw_entry = in_window & (desv < -d)
    entries = raw_entry.shift(1).fillna(False) & in_window
    entries = entries.astype(bool)

    n = len(df)
    entry_idx = pd.Series(np.where(entries, np.arange(n), np.nan), index=df.index)
    entry_idx_ffill = entry_idx.ffill()
    bars_since_entry = pd.Series(np.arange(n), index=df.index) - entry_idx_ffill

    exit_sma = close > sma
    exit_window_end = ~in_window
    exit_time = bars_since_entry >= h

    has_open_ref = entry_idx_ffill.notna()
    exits = (exit_sma | exit_window_end | exit_time) & has_open_ref
    exits = exits.fillna(False).astype(bool)

    return entries, exits