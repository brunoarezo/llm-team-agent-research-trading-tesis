import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rsi_w": (2, 10, "int"),
    "rsi_buy": (10, 25, "float"),
    "sma_w": (10, 30, "int"),
    "hold_max": (4, 10, "int"),
}


def _rsi(close, rsi_w):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_w, adjust=False, min_periods=rsi_w).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_w, adjust=False, min_periods=rsi_w).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~(avg_gain == 0.0) | ~(avg_loss == 0.0), 50.0)
    return rsi


def _atr(df, atr_w=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_w, adjust=False, min_periods=atr_w).mean()
    return atr


def indicators(df, rsi_w, rsi_buy, sma_w, hold_max):
    close = df["close"]
    rsi = _rsi(close, rsi_w)
    sma = close.rolling(window=sma_w, min_periods=sma_w).mean()
    atr = _atr(df, 14)

    out = pd.DataFrame(index=df.index)
    out["rsi"] = rsi
    out["sma"] = sma
    out["atr"] = atr
    out["stop_level"] = close - 2.5 * atr
    return out


def generate_signals(df, rsi_w, rsi_buy, sma_w, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, rsi_w, rsi_buy, sma_w, hold_max)
    rsi = ind["rsi"]
    sma = ind["sma"]
    atr = ind["atr"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = close.to_numpy()
    rsi_arr = rsi.to_numpy()
    sma_arr = sma.to_numpy()
    atr_arr = atr.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            cur_close = close_arr[t]
            cur_sma = sma_arr[t]

            hit_target = (not np.isnan(cur_sma)) and (cur_close > cur_sma)
            hit_time = bars_held >= hold_max
            hit_stop = cur_close <= stop_price

            if hit_target or hit_time or hit_stop:
                exits.iloc[t] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan
                continue

        if not in_position:
            r = rsi_arr[t]
            a = atr_arr[t]
            if (not np.isnan(r)) and (not np.isnan(a)) and r < rsi_buy:
                entries.iloc[t] = True
                in_position = True
                entry_idx = t
                entry_price = close_arr[t]
                stop_price = entry_price - 2.5 * a

    return entries, exits