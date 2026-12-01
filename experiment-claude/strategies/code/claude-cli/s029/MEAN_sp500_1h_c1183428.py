import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k": (0.1, 2.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_atr, k, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    drop_2bars = close.shift(2) - close
    norm_drop = drop_2bars / atr

    two_down = (close < close.shift(1)) & (close.shift(1) < close.shift(2))

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["drop_2bars"] = drop_2bars
    out["norm_drop"] = norm_drop
    out["two_down"] = two_down.astype(float)
    out["threshold_k"] = float(k)
    return out


def generate_signals(df, n_atr, k, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    drop_2bars = close.shift(2) - close
    norm_drop = drop_2bars / atr

    two_down = (close < close.shift(1)) & (close.shift(1) < close.shift(2))

    entries = two_down & (norm_drop > k) & atr.notna()
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_idx_list = np.flatnonzero(entries.to_numpy())
    entry_set = set(entry_idx_list.tolist())

    close_vals = close.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            up_close = close_vals[i] > close_vals[i - 1] if i > 0 else False
            if up_close or bars_in_trade >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if i in entry_set:
            in_position = True
            bars_in_trade = 0

    return entries, exits