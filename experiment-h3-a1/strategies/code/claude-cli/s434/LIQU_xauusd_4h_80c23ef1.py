import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_atr": (0.5, 3.0, "float"),
    "vol_mult": (1.1, 3.0, "float"),
    "hold_bars": (2, 10, "int"),
    "atr_len": (10, 40, "int"),
}


def indicators(df, drop_atr, vol_mult, hold_bars, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_len, adjust=False, min_periods=atr_len).mean()

    ret_2bar = close / close.shift(2) - 1.0
    atr_pct = atr / close
    drop_in_atr = ret_2bar / atr_pct.replace(0.0, np.nan)

    vol_median50 = volume.rolling(50, min_periods=50).median()
    vol_ratio = volume / vol_median50.replace(0.0, np.nan)

    range_2bar_high = high.rolling(2, min_periods=2).max()
    range_2bar_low = low.rolling(2, min_periods=2).min()
    range_2bar = (range_2bar_high - range_2bar_low).replace(0.0, np.nan)
    close_pos_in_range = (close - range_2bar_low) / range_2bar

    recovery_in_atr = (close - close) * 0.0  # placeholder continuous series below

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret_2bar": ret_2bar,
            "drop_in_atr": drop_in_atr,
            "vol_ratio": vol_ratio,
            "close_pos_in_range": close_pos_in_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_atr, vol_mult, hold_bars, atr_len):
    ind = indicators(df, drop_atr, vol_mult, hold_bars, atr_len)

    drop_condition = ind["drop_in_atr"] < -drop_atr
    vol_condition = ind["vol_ratio"] > vol_mult
    close_condition = ind["close_pos_in_range"] <= 0.25

    raw_signal = drop_condition & vol_condition & close_condition
    raw_signal = raw_signal.fillna(False)

    entries = raw_signal.shift(1)
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    close = df["close"]
    atr = ind["atr"]

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    for i in entry_idx:
        entry_price = close_arr[i]
        entry_atr = atr_arr[i]
        if not np.isfinite(entry_atr) or entry_atr <= 0:
            exit_idx = min(i + hold_bars, n - 1)
            exits.iloc[exit_idx] = True
            continue

        recovery_threshold = entry_price + (drop_atr / 2.0) * entry_atr
        max_idx = min(i + hold_bars, n - 1)

        exit_idx = max_idx
        for j in range(i + 1, max_idx + 1):
            if close_arr[j] >= recovery_threshold:
                exit_idx = j
                break

        exits.iloc[exit_idx] = True

    exits = exits.astype(bool)

    return entries, exits