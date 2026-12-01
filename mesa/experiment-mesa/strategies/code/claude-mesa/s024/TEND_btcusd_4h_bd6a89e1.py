import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (20, 220, "int"),
    "pb_lo": (0.1, 1.8, "float"),
    "pb_w": (0.5, 3.2, "float"),
    "hold_bars": (4, 36, "int"),
}


def indicators(df, n_trend, pb_lo, pb_w, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(n_trend, min_periods=n_trend).mean()

    hh_prev = high.rolling(20, min_periods=20).max().shift(1)

    bar_range = (high - low)
    atr = bar_range.rolling(100, min_periods=100).mean()

    depth = (hh_prev - close) / atr

    is_midnight = df.index.hour == 0

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["hh_prev"] = hh_prev
    out["atr"] = atr
    out["depth"] = depth
    out["is_midnight"] = is_midnight
    out["uptrend"] = close > sma
    out["in_band"] = (depth >= pb_lo) & (depth <= pb_lo + pb_w)
    return out


def generate_signals(df, n_trend, pb_lo, pb_w, hold_bars):
    ind = indicators(df, n_trend, pb_lo, pb_w, hold_bars)
    n = len(df)

    close = df["close"]
    hh_prev = ind["hh_prev"]
    uptrend = ind["uptrend"]
    in_band = ind["in_band"]
    is_midnight = ind["is_midnight"].values
    valid = uptrend & in_band & (~ind["is_midnight"]) & hh_prev.notna() & ind["sma"].notna() & ind["atr"].notna()
    valid = valid.values

    close_vals = close.values
    hh_vals = hh_prev.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_hh = np.nan

    for t in range(n):
        if in_position:
            bars_since = t - entry_idx
            if bars_since >= 1:
                recovered = close_vals[t] > entry_hh
                hit_hold = bars_since >= hold_bars
                if recovered:
                    exits[t] = True
                    in_position = False
                elif hit_hold:
                    if not is_midnight[t]:
                        exits[t] = True
                        in_position = False
                    # si es medianoche, se posterga a la siguiente barra operable
                    # (no se fuerza salida aqui; se seguira evaluando recovered/hold
                    # en barras posteriores hasta encontrar una barra no-medianoche)
            continue

        if valid[t]:
            entries[t] = True
            in_position = True
            entry_idx = t
            entry_hh = hh_vals[t]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s