import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_n": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "k": (0.5, 4.0, "float"),
    "vol_n": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ret_n, atr_n, k, vol_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_pct = atr / close

    cum_ret = close.pct_change(ret_n)
    threshold = -k * atr_pct

    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean()
    sma_close = close.rolling(ret_n, min_periods=ret_n).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pct": atr_pct,
            "cum_ret": cum_ret,
            "threshold": threshold,
            "vol_avg": vol_avg,
            "sma_close": sma_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ret_n, atr_n, k, vol_n, hold_max):
    ind = indicators(df, ret_n, atr_n, k, vol_n, hold_max)

    drop_extended = ind["cum_ret"] < ind["threshold"]
    vol_contract = df["volume"] < ind["vol_avg"]
    bullish_bar = df["close"] > df["open"]

    entry_raw = (drop_extended & vol_contract & bullish_bar).fillna(False)

    n = len(df)
    close_arr = df["close"].to_numpy(copy=True)
    sma_arr = ind["sma_close"].to_numpy(copy=True)
    entry_raw_arr = entry_raw.to_numpy(copy=True)

    entries_final = np.zeros(n, dtype=bool)
    exits_final = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            sma_val = sma_arr[i]
            cond_sma = (not math.isnan(sma_val)) and (close_arr[i] > sma_val)
            cond_hold = bars_in_pos >= hold_max
            if cond_sma or cond_hold:
                exits_final[i] = True
                in_position = False
                bars_in_pos = 0
                continue

        if (not in_position) and entry_raw_arr[i]:
            entries_final[i] = True
            in_position = True
            bars_in_pos = 0

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits_final, index=df.index)
    return entries, exits