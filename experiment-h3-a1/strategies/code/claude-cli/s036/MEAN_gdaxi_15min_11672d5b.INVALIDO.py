import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.1, 1.5, "float"),
    "r_bars": (2, 12, "int"),
    "fill_frac": (0.2, 0.9, "float"),
    "stop_atr": (0.1, 1.0, "float"),
    "atr_d": (5, 30, "int"),
}


def _daily_context(df, atr_d):
    day = pd.Series(df.index.normalize(), index=df.index)

    daily_h = df["high"].groupby(day).max()
    daily_l = df["low"].groupby(day).min()
    daily_c = df["close"].groupby(day).last()

    prev_close = daily_c.shift(1)
    tr = pd.concat(
        [
            daily_h - daily_l,
            (daily_h - prev_close).abs(),
            (daily_l - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_d, min_periods=atr_d).mean().shift(1)

    return day, prev_close, atr


def _session_close_mask(df):
    times = pd.Index(df.index.time)
    end_time = pd.Series(times).mode().iloc[0]
    return pd.Series(times == end_time, index=df.index)


def indicators(df, gap_min, r_bars, fill_frac, stop_atr, atr_d):
    day, prev_close, atr = _daily_context(df, atr_d)

    atr_intraday = day.map(atr)
    prevclose_intraday = day.map(prev_close)
    open_first = df["open"].groupby(day).transform("first")
    bar_pos = df.groupby(day).cumcount()

    gap = (open_first - prevclose_intraday) / atr_intraday
    target_level = open_first + fill_frac * gap.abs() * atr_intraday

    stop_ref_low = df["low"].groupby(day).cummin()
    stop_level_running = stop_ref_low - stop_atr * atr_intraday

    confirm_break = (df["close"] > df["high"].shift(1)).astype(float)
    within_window = ((bar_pos >= 1) & (bar_pos <= r_bars)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["atr_diario"] = atr_intraday
    out["prev_close_sesion"] = prevclose_intraday
    out["open_apertura"] = open_first
    out["bar_pos"] = bar_pos.astype(float)
    out["target_level"] = target_level
    out["stop_level_running"] = stop_level_running
    out["confirm_break"] = confirm_break
    out["within_window"] = within_window
    return out


def generate_signals(df, gap_min, r_bars, fill_frac, stop_atr, atr_d):
    day, prev_close, atr = _daily_context(df, atr_d)

    atr_intraday = day.map(atr)
    prevclose_intraday = day.map(prev_close)
    open_first = df["open"].groupby(day).transform("first")
    bar_pos = df.groupby(day).cumcount()

    gap = (open_first - prevclose_intraday) / atr_intraday
    confirm = df["close"] > df["high"].shift(1)

    raw_entry = (
        (gap < -gap_min)
        & (bar_pos >= 1)
        & (bar_pos <= r_bars)
        & confirm
    ).fillna(False)

    entries = raw_entry & (raw_entry.groupby(day).cumsum() == 1)

    target_level = open_first + fill_frac * gap.abs() * atr_intraday

    stop_ref_low = df["low"].groupby(day).cummin()
    entry_stop_ref = stop_ref_low.where(entries)
    entry_stop_ref_ffill = entry_stop_ref.groupby(day).ffill()
    stop_level = entry_stop_ref_ffill - stop_atr * atr_intraday

    entered_flag = entries.groupby(day).cumsum()
    after_entry = (entered_flag.groupby(day).shift(1).fillna(0) > 0)

    is_session_close = _session_close_mask(df)

    exit_target = df["close"] >= target_level
    exit_stop = df["close"] <= stop_level

    raw_exit = (after_entry & (exit_target | exit_stop | is_session_close)).fillna(False)
    exits = raw_exit & (raw_exit.groupby(day).cumsum() == 1)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits