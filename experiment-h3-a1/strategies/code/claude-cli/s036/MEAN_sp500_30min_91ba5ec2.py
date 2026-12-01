import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_len": (10, 150, "int"),
    "tp_atr": (0.5, 3.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "hold_bars": (5, 40, "int"),
    "body_pct": (0.5, 0.9, "float"),
}

ATR_LEN = 14


def _atr(df, length):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(length, min_periods=length).mean()


def _session_masks(idx):
    t = idx.time
    rth_start = pd.Timestamp("13:30").time()
    rth_end = pd.Timestamp("20:00").time()
    entry_start = pd.Timestamp("14:00").time()
    entry_end = pd.Timestamp("19:00").time()
    session_close_start = pd.Timestamp("19:30").time()

    rth_mask = pd.Series((t >= rth_start) & (t <= rth_end), index=idx)
    entry_time_mask = pd.Series((t >= entry_start) & (t <= entry_end), index=idx)
    session_close_mask = pd.Series(t == session_close_start, index=idx)
    return rth_mask, entry_time_mask, session_close_mask


def _prev_session_low(df, rth_mask):
    dates = pd.Series(df.index.date, index=df.index)
    rth_low_only = df["low"].where(rth_mask)
    daily_rth_low = rth_low_only.groupby(dates).min()
    prev_daily_low = daily_rth_low.shift(1)
    ref_low = dates.map(prev_daily_low)
    ref_low.index = df.index
    return ref_low.astype(float), dates


def _trading_day_number(dates):
    unique_days = sorted(dates.unique())
    day_to_num = {d: i for i, d in enumerate(unique_days)}
    return dates.map(day_to_num).astype(float)


def indicators(df, trend_len, tp_atr, stop_atr, hold_bars, body_pct):
    rth_mask, entry_time_mask, session_close_mask = _session_masks(df.index)
    ref_low, dates = _prev_session_low(df, rth_mask)

    sma_trend = df["close"].rolling(trend_len, min_periods=trend_len).mean()
    atr = _atr(df, ATR_LEN)

    bar_range = df["high"] - df["low"]
    close_position = (df["close"] - df["low"]) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["ref_low"] = ref_low
    out["close_position"] = close_position
    out["rth_mask"] = rth_mask.astype(float)
    out["entry_time_mask"] = entry_time_mask.astype(float)
    out["session_close_mask"] = session_close_mask.astype(float)
    return out


def generate_signals(df, trend_len, tp_atr, stop_atr, hold_bars, body_pct):
    rth_mask, entry_time_mask, session_close_mask = _session_masks(df.index)
    ref_low, dates = _prev_session_low(df, rth_mask)
    day_num = _trading_day_number(dates)

    sma_trend = df["close"].rolling(trend_len, min_periods=trend_len).mean()
    atr = _atr(df, ATR_LEN)

    bar_range = df["high"] - df["low"]
    close_position = (df["close"] - df["low"]) / bar_range.replace(0, np.nan)

    trend_ok = df["close"] > sma_trend
    low_break = df["low"] < ref_low
    close_recover = df["close"] > ref_low
    absorption = close_position > body_pct

    raw_entry = (
        trend_ok
        & entry_time_mask
        & low_break
        & close_recover
        & absorption
        & ref_low.notna()
        & atr.notna()
    )
    raw_entry = raw_entry.fillna(False)

    cum_signals_today = raw_entry.groupby(dates).cumsum()
    entries = raw_entry & (cum_signals_today == 1)

    bar_pos = np.arange(len(df))
    last_entry_idx = pd.Series(
        np.where(entries, bar_pos, np.nan), index=df.index
    ).ffill()
    bars_since_entry = bar_pos - last_entry_idx

    entry_low_ffill = pd.Series(
        np.where(entries, df["low"], np.nan), index=df.index
    ).ffill()
    entry_ref_low_ffill = pd.Series(
        np.where(entries, ref_low, np.nan), index=df.index
    ).ffill()
    entry_atr_ffill = pd.Series(
        np.where(entries, atr, np.nan), index=df.index
    ).ffill()
    entry_day_num_ffill = pd.Series(
        np.where(entries, day_num, np.nan), index=df.index
    ).ffill()

    has_open_ref = entry_low_ffill.notna() & entry_ref_low_ffill.notna() & entry_atr_ffill.notna()

    target_level = entry_ref_low_ffill + tp_atr * entry_atr_ffill
    stop_level = entry_low_ffill - stop_atr * entry_atr_ffill

    tp_hit = df["close"] > target_level
    stop_hit = df["close"] < stop_level
    hold_exceeded = bars_since_entry >= hold_bars
    forced_day_exit = session_close_mask & (day_num == (entry_day_num_ffill + 1))

    raw_exit = (tp_hit | stop_hit | hold_exceeded | forced_day_exit) & has_open_ref
    exits = raw_exit & (bars_since_entry >= 1)
    exits = exits.fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits