import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "open_window_bars": (1, 6, "int"),
    "signal_min_ret": (0.0, 0.5, "float"),
    "entry_bars_before_close": (1, 8, "int"),
    "stop_atr_mult": (1.0, 100.0, "float"),
}


def _session_core(df, open_window_bars, signal_min_ret, entry_bars_before_close, stop_atr_mult):
    idx = df.index
    day_key = pd.Series(idx.date, index=idx)

    # --- bar position within the session, counted only from past/current bars (causal) ---
    bar_num = day_key.groupby(day_key).cumcount()
    bar_num = pd.Series(bar_num.values, index=idx)

    # --- fixed clock-time targets, derived only from each bar's own timestamp ---
    date_only = pd.Series(idx.normalize(), index=idx)
    session_close_ts = date_only + pd.Timedelta(hours=16, minutes=0)
    entry_target_ts = session_close_ts - pd.Timedelta(minutes=30 * entry_bars_before_close)
    last_bar_target_ts = session_close_ts - pd.Timedelta(minutes=30)

    is_entry_bar = pd.Series(idx.values == entry_target_ts.values, index=idx)
    is_last_bar = pd.Series(idx.values == last_bar_target_ts.values, index=idx)

    # --- opening-window return, known only once the window's last bar has closed ---
    day_open = df.groupby(day_key)["open"].transform("first")

    window_end_close_raw = pd.Series(
        np.where(bar_num.values == (open_window_bars - 1), df["close"].values, np.nan),
        index=idx,
    )
    window_end_close = window_end_close_raw.groupby(day_key).ffill()
    window_ret = window_end_close / day_open - 1.0

    # --- ATR(20), fully causal ---
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20, min_periods=20).mean()

    # --- entry condition ---
    positive_cond = window_ret > 0
    threshold_cond = window_ret.abs() * 100.0 > signal_min_ret
    signal_ok = window_ret.notna() & positive_cond & threshold_cond

    entries_raw = signal_ok & is_entry_bar

    # --- track entry price / ATR at entry, forward-filled only within the same day (causal) ---
    entry_price_raw = pd.Series(np.where(entries_raw, df["close"].values, np.nan), index=idx)
    entry_price_ffill = entry_price_raw.groupby(day_key).ffill()

    atr_at_entry_raw = pd.Series(np.where(entries_raw, atr.values, np.nan), index=idx)
    atr_at_entry_ffill = atr_at_entry_raw.groupby(day_key).ffill()

    stop_level = entry_price_ffill - stop_atr_mult * atr_at_entry_ffill

    stop_hit = entry_price_ffill.notna() & (df["close"] <= stop_level)

    out = {
        "bar_num": bar_num,
        "window_ret": window_ret,
        "atr": atr,
        "is_entry_bar": is_entry_bar,
        "is_last_bar": is_last_bar,
        "entry_price_ffill": entry_price_ffill,
        "stop_level": stop_level,
        "entries_raw": entries_raw,
        "stop_hit": stop_hit,
    }
    return out


def indicators(df, open_window_bars, signal_min_ret, entry_bars_before_close, stop_atr_mult):
    core = _session_core(
        df, open_window_bars, signal_min_ret, entry_bars_before_close, stop_atr_mult
    )
    result = pd.DataFrame(
        {
            "bar_num": core["bar_num"],
            "window_ret": core["window_ret"],
            "atr": core["atr"],
            "entry_price_ffill": core["entry_price_ffill"],
            "stop_level": core["stop_level"],
        },
        index=df.index,
    )
    return result


def generate_signals(df, open_window_bars, signal_min_ret, entry_bars_before_close, stop_atr_mult):
    core = _session_core(
        df, open_window_bars, signal_min_ret, entry_bars_before_close, stop_atr_mult
    )

    entries = core["entries_raw"].fillna(False).astype(bool)

    exits = (core["is_last_bar"] | core["stop_hit"]).fillna(False).astype(bool)

    return entries, exits