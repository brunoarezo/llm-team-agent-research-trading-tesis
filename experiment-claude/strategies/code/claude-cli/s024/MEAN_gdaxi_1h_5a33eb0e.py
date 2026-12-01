import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "gap_threshold": (0.2, 1.5, "float"),
    "vol_ratio": (1.0, 3.0, "float"),
    "vol_lookback": (5, 40, "int"),
    "stop_mult": (0.5, 3.0, "float"),
}


def _session_open_flags(df):
    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)
    is_open = day_series.ne(day_series.shift(1))
    return is_open, day


def _daily_atr_known(df, atr_period):
    daily = df.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_known = atr.shift(1)
    return atr_known, daily["close"]


def indicators(df, atr_period, gap_threshold, vol_ratio, vol_lookback, stop_mult):
    is_open, day = _session_open_flags(df)
    atr_known, daily_close = _daily_atr_known(df, atr_period)
    prev_close_daily = daily_close.shift(1)

    day_index = pd.Index(day)
    atr_mapped = pd.Series(
        atr_known.reindex(day_index).to_numpy(), index=df.index
    )
    prev_close_mapped = pd.Series(
        prev_close_daily.reindex(day_index).to_numpy(), index=df.index
    )

    valid_atr = atr_mapped.notna() & (atr_mapped > 0)
    gap = (df["open"] - prev_close_mapped) / atr_mapped.where(valid_atr)
    gap_at_open = gap.where(is_open)

    open_volume = df["volume"].where(is_open)
    open_volume_hist = open_volume.dropna()
    median_open_vol = (
        open_volume_hist.rolling(vol_lookback, min_periods=vol_lookback)
        .median()
        .shift(1)
    )
    median_open_vol_full = median_open_vol.reindex(df.index)
    open_vol_ratio = df["volume"] / median_open_vol_full.where(median_open_vol_full > 0)

    out = pd.DataFrame(index=df.index)
    out["atr_daily_known"] = atr_mapped
    out["prev_session_close"] = prev_close_mapped
    out["gap_atr"] = gap_at_open
    out["is_session_open"] = is_open.astype(float)
    out["median_open_volume"] = median_open_vol_full
    out["open_volume_ratio"] = open_vol_ratio
    return out


def generate_signals(df, atr_period, gap_threshold, vol_ratio, vol_lookback, stop_mult):
    ind = indicators(df, atr_period, gap_threshold, vol_ratio, vol_lookback, stop_mult)

    is_open = (ind["is_session_open"] > 0.5).to_numpy()
    gap_at_open = ind["gap_atr"].to_numpy()
    prev_close = ind["prev_session_close"].to_numpy()
    vol_ratio_series = ind["open_volume_ratio"].to_numpy()
    atr_daily = ind["atr_daily_known"].to_numpy()

    entry_raw = np.zeros(len(df), dtype=bool)
    for i in range(len(df)):
        if not is_open[i]:
            continue
        g = gap_at_open[i]
        vr = vol_ratio_series[i]
        if math.isnan(g) or math.isnan(vr):
            continue
        if (g < -gap_threshold) and (vr >= vol_ratio):
            entry_raw[i] = True

    close = df["close"].to_numpy()
    n = len(df)

    entries = [False] * n
    exits = [False] * n

    in_position = False
    entry_target = np.nan
    entry_stop = np.nan

    for i in range(n):
        if in_position:
            price_now = close[i]
            recovered = (not math.isnan(entry_target)) and price_now >= entry_target
            stopped = (not math.isnan(entry_stop)) and price_now <= entry_stop
            session_end = bool(is_open[i]) and i > 0

            if recovered or stopped or session_end:
                exits[i] = True
                in_position = False
                entry_target = np.nan
                entry_stop = np.nan
                continue

        if (not in_position) and entry_raw[i]:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            entry_target = prev_close[i]
            atr_val = atr_daily[i]
            if math.isnan(atr_val):
                entry_stop = -np.inf
            else:
                entry_stop = entry_price - stop_mult * atr_val

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)
    return entries, exits