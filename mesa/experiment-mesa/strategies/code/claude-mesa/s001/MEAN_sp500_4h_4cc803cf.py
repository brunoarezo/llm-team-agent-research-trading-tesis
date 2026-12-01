import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "k_atr": (0.4, 2.2, "float"),
    "trend_len": (40, 200, "int"),
}


def indicators(df, ma_len, k_atr, trend_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=20, min_periods=20).mean()

    trend = close.rolling(window=trend_len, min_periods=trend_len).mean()

    anchor_dist = close - (sma - k_atr * atr)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["trend"] = trend
    out["anchor_dist"] = anchor_dist
    return out


def generate_signals(df, ma_len, k_atr, trend_len):
    ind = indicators(df, ma_len, k_atr, trend_len)
    close = df["close"]

    sma = ind["sma"]
    atr = ind["atr"]
    trend = ind["trend"]

    valid = sma.notna() & atr.notna() & trend.notna()

    cond_dip = close <= (sma - k_atr * atr)
    cond_trend = close > trend

    entry_signal = valid & cond_dip & cond_trend

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = None

    close_arr = close.values
    sma_arr = sma.values
    atr_arr = atr.values
    entry_sig_arr = entry_signal.values

    for t in range(n - 1):
        if not in_position:
            if entry_sig_arr[t]:
                entries.iloc[t + 1] = True
                in_position = True
                entry_price = close_arr[t + 1]
        else:
            anchor_hit = close_arr[t] >= sma_arr[t] if not np.isnan(sma_arr[t]) else False
            stop_hit = (
                close_arr[t] <= entry_price - 4.0 * atr_arr[t]
                if not np.isnan(atr_arr[t])
                else False
            )
            if anchor_hit or stop_hit:
                exits.iloc[t + 1] = True
                in_position = False
                entry_price = None

    return entries, exits