import pandas as pd
import numpy as np

PARAM_SPACE = {
    "asia_bars": (16, 32, "int"),
    "atr_len": (10, 30, "int"),
    "drop_mult": (0.5, 2.5, "float"),
    "trend_len": (20, 80, "int"),
    "hold_bars": (4, 24, "int"),
}

OPEN_FROM = 7
WINDOW_HOURS = 4
STOP_MULT = 2.0


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, asia_bars, atr_len, drop_mult, trend_len, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr = _atr(df, atr_len)

    close_prev = close.shift(1)
    high_prev = high.shift(1)
    low_prev = low.shift(1)

    close_asia_ago = close.shift(1 + asia_bars)

    atr_prev = atr.shift(1)
    d = (close_prev - close_asia_ago) / atr_prev.replace(0, np.nan)

    midpoint_prev = (high_prev + low_prev) / 2.0
    absorption = close_prev > midpoint_prev

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()
    sma_trend_prev = sma_trend.shift(1)
    no_breakdown = close_prev > sma_trend_prev

    hour = df.index.hour
    in_window = (hour >= OPEN_FROM) & (hour < OPEN_FROM + WINDOW_HOURS)

    out = pd.DataFrame(index=df.index)
    out["asian_shift_d"] = d
    out["close_prev"] = close_prev
    out["close_asia_ago"] = close_asia_ago
    out["atr_prev"] = atr_prev
    out["midpoint_prev"] = midpoint_prev
    out["absorption"] = absorption.astype(float)
    out["sma_trend_prev"] = sma_trend_prev
    out["no_breakdown"] = no_breakdown.astype(float)
    out["in_window"] = in_window.astype(float)
    return out


def generate_signals(df, asia_bars, atr_len, drop_mult, trend_len, hold_bars):
    close = df["close"]
    ind = indicators(df, asia_bars, atr_len, drop_mult, trend_len, hold_bars)

    d = ind["asian_shift_d"]
    absorption = ind["absorption"] > 0.5
    no_breakdown = ind["no_breakdown"] > 0.5
    in_window = ind["in_window"] > 0.5

    valid = d.notna() & ind["atr_prev"].notna() & ind["sma_trend_prev"].notna()

    entries = (
        in_window
        & (d <= -drop_mult)
        & absorption
        & no_breakdown
        & valid
    ).fillna(False)

    entries = entries & (~entries.shift(1).fillna(False))

    n = len(df)
    exits = pd.Series(False, index=df.index)

    atr = ind["atr_prev"]
    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = close.to_numpy()
    close_asia_ago_vals = ind["close_asia_ago"].to_numpy()
    atr_vals = atr.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        target_price = close_asia_ago_vals[i]
        atr_at_entry = atr_vals[i]
        if np.isnan(target_price) or np.isnan(atr_at_entry):
            continue
        stop_price = entry_price - STOP_MULT * atr_at_entry

        exit_j = None
        last_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, last_j + 1):
            cj = close_vals[j]
            if cj >= target_price:
                exit_j = j
                break
            if cj < stop_price:
                exit_j = j
                break
        if exit_j is None:
            exit_j = last_j
        exits.iloc[exit_j] = True

    return entries, exits