import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_period": (20, 60, "int"),
    "atr_period": (10, 30, "int"),
    "k_atr": (1.0, 3.0, "float"),
    "stop_k_atr": (0.8, 2.5, "float"),
    "max_bars": (6, 30, "int"),
}


def indicators(df, sma_period, atr_period, k_atr, stop_k_atr, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_period).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    lower_band = sma - k_atr * atr
    dist_to_band = close - lower_band

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["lower_band"] = lower_band
    out["dist_to_band"] = dist_to_band
    out["reject_low"] = close - low
    return out


def generate_signals(df, sma_period, atr_period, k_atr, stop_k_atr, max_bars):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, sma_period, atr_period, k_atr, stop_k_atr, max_bars)
    sma = ind["sma"]
    atr = ind["atr"]
    lower_band = ind["lower_band"]

    session_hour = df.index.hour + df.index.minute / 60.0
    in_session = (session_hour >= 9.5) & (session_hour < 16.0)

    rejects_low = close > low

    raw_entry = (close < lower_band) & rejects_low & in_session
    raw_entry = raw_entry.fillna(False)

    valid = sma.notna() & atr.notna() & lower_band.notna()
    raw_entry = raw_entry & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = 0.0
    stop_price = 0.0
    bars_in_trade = 0

    close_vals = close.values
    sma_vals = sma.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                current_atr = atr_vals[i]
                if np.isnan(current_atr):
                    current_atr = 0.0
                stop_price = entry_price - stop_k_atr * current_atr
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            price_now = close_vals[i]
            sma_now = sma_vals[i]

            exit_signal = False
            if not np.isnan(sma_now) and price_now > sma_now:
                exit_signal = True
            if price_now < stop_price:
                exit_signal = True
            if bars_in_trade >= max_bars:
                exit_signal = True

            if exit_signal:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits