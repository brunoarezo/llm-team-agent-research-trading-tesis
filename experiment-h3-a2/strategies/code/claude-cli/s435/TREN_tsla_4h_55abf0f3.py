import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_mult": (0.2, 2.0, "float"),
    "atr_len": (5, 60, "int"),
    "trend_len": (10, 150, "int"),
    "hold_bars": (1, 10, "int"),
    "stop_mult": (0.5, 4.0, "float"),
}


def _session_first_bar_mask(df):
    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)
    is_first = day_series != day_series.shift(1)
    is_first.iloc[0] = True
    return is_first


def _prev_session_close(df, is_first):
    day = pd.Series(df.index.normalize(), index=df.index)
    prev_day_last_close = df["close"].where(is_first.shift(1, fill_value=False) |
                                             (day != day.shift(-1).fillna(day)))
    last_close_of_day = df["close"].where(
        day != day.shift(-1)
    )
    last_close_of_day = last_close_of_day.ffill()
    prev_close_for_first = last_close_of_day.shift(1)
    return prev_close_for_first


def indicators(df, gap_mult, atr_len, trend_len, hold_bars, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_rel = atr / prev_close

    is_first = _session_first_bar_mask(df)
    prev_session_close = _prev_session_close(df, is_first)

    gap = (open_ / prev_session_close) - 1.0
    gap = gap.where(is_first)

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    bar_confirms = (close > open_)

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first
    out["gap"] = gap
    out["atr_rel"] = atr_rel
    out["gap_threshold"] = gap_mult * atr_rel
    out["sma_trend"] = sma_trend
    out["bar_confirms"] = bar_confirms
    out["close"] = close
    return out


def generate_signals(df, gap_mult, atr_len, trend_len, hold_bars, stop_mult):
    ind = indicators(df, gap_mult, atr_len, trend_len, hold_bars, stop_mult)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond = (
        ind["is_first_bar"]
        & ind["gap"].notna()
        & (ind["gap"] > ind["gap_threshold"])
        & ind["bar_confirms"]
        & (close > ind["sma_trend"])
    )

    entry_atr_rel = ind["atr_rel"]

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr_at_entry = np.nan

    close_vals = close.values
    sma_vals = ind["sma_trend"].values
    entry_cond_vals = entry_cond.values
    atr_rel_vals = entry_atr_rel.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr_at_entry = atr_rel_vals[i] * close_vals[i] if not np.isnan(atr_rel_vals[i]) else np.nan
        else:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_mult * entry_atr_at_entry if not np.isnan(entry_atr_at_entry) else -np.inf
            cond_time = bars_held >= hold_bars
            cond_stop = close_vals[i] < stop_level
            cond_trend = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])

            if cond_time or cond_stop or cond_trend:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr_at_entry = np.nan

    return entries, exits