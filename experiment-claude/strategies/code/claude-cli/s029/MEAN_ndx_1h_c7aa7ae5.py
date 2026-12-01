import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (1.2, 3.5, "float"),
    "vol_n": (5, 40, "int"),
    "k": (0.3, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, vol_mult, vol_n, k, atr_n, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    down_bar = close < open_
    down_streak2 = down_bar & down_bar.shift(1)

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range
    close_pos = close_pos.fillna(0.5)

    vol_avg_prev = volume.shift(1).rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_avg_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    ret_2bar = close / close.shift(2) - 1.0
    atr_frac = atr / close
    threshold_ret = -k * atr_frac

    return pd.DataFrame(
        {
            "close_pos": close_pos,
            "vol_ratio": vol_ratio,
            "ret_2bar": ret_2bar,
            "atr_frac": atr_frac,
            "threshold_ret": threshold_ret,
            "down_streak2": down_streak2.astype(float),
        },
        index=df.index,
    )


def generate_signals(df, vol_mult, vol_n, k, atr_n, hold_bars):
    ind = indicators(df, vol_mult, vol_n, k, atr_n, hold_bars)
    high = df["high"]
    close = df["close"]

    cond_streak = ind["down_streak2"] > 0.5
    cond_close_pos = ind["close_pos"] <= 0.25
    cond_vol = ind["vol_ratio"] >= vol_mult
    cond_ret = ind["ret_2bar"] <= ind["threshold_ret"]

    raw_entry = cond_streak & cond_close_pos & cond_vol & cond_ret
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_bar_high = np.nan

    close_vals = close.values
    high_vals = high.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_vals[i] > entry_bar_high or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_bar_high = np.nan
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_bar_high = high_vals[i]

    return entries, exits