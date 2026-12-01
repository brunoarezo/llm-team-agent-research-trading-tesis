import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (15, 90, "int"),
    "pos_in_range_min": (0.4, 0.85, "float"),
    "hold_bars": (8, 60, "int"),
    "stop_atr": (1.0, 3.5, "float"),
}


def indicators(df, lookback_bars, pos_in_range_min, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hh_prev = high.rolling(lookback_bars).max().shift(1)
    ll_prev = low.rolling(lookback_bars).min().shift(1)

    range_width = (hh_prev - ll_prev).replace(0, np.nan)
    pos_in_range = (close - ll_prev) / range_width
    pos_in_range = pos_in_range.clip(lower=0.0, upper=1.0)

    pos_in_range_avg_prev10 = pos_in_range.shift(1).rolling(10).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20).mean()

    breakout = close > hh_prev

    out = pd.DataFrame(index=df.index)
    out["hh_prev"] = hh_prev
    out["ll_prev"] = ll_prev
    out["pos_in_range"] = pos_in_range
    out["pos_in_range_avg_prev10"] = pos_in_range_avg_prev10
    out["atr20"] = atr20
    out["breakout"] = breakout.astype(float)
    return out


def generate_signals(df, lookback_bars, pos_in_range_min, hold_bars, stop_atr):
    ind = indicators(df, lookback_bars, pos_in_range_min, hold_bars, stop_atr)
    close = df["close"]

    breakout = ind["breakout"].astype(bool)
    base_high_ok = ind["pos_in_range_avg_prev10"] >= pos_in_range_min

    entries_raw = breakout & base_high_ok & ind["hh_prev"].notna() & ind["pos_in_range_avg_prev10"].notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan
    atr_vals = ind["atr20"].to_numpy()
    close_vals = close.to_numpy()
    entries_raw_vals = entries_raw.to_numpy()

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                stop_price = entry_price - stop_atr * atr_vals[i]
        else:
            bars_held = i - entry_idx
            hit_stop = close_vals[i] < stop_price
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan

    return entries, exits