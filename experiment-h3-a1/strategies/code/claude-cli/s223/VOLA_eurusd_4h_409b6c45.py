import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 28, "int"),
    "hist_n": (60, 240, "int"),
    "pct_in": (0.05, 0.30, "float"),
    "hold_max": (3, 20, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, hist_n, pct_in, hold_max):
    atr = _atr(df, atr_n)

    atr_pct_rank = atr.rolling(hist_n, min_periods=hist_n).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    atr_median = atr.rolling(hist_n, min_periods=hist_n).median()

    neutral_win = max(2, hist_n // 4)
    roll_high = df["high"].rolling(neutral_win, min_periods=neutral_win).max()
    roll_low = df["low"].rolling(neutral_win, min_periods=neutral_win).min()
    rng = (roll_high - roll_low).replace(0, np.nan)
    close_pos = (df["close"] - roll_low) / rng

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["atr_median"] = atr_median
    out["close_pos"] = close_pos
    out["bull_bar"] = (df["close"] > df["open"]).astype(float)
    return out


def generate_signals(df, atr_n, hist_n, pct_in, hold_max):
    ind = indicators(df, atr_n, hist_n, pct_in, hold_max)

    compression = ind["atr_pct_rank"] <= pct_in
    neutral_structure = (ind["close_pos"] >= 0.35) & (ind["close_pos"] <= 0.65)
    bull_bar = df["close"] > df["open"]

    entries = compression & neutral_structure & bull_bar
    entries = entries.fillna(False)

    vol_normalized = ind["atr"] >= ind["atr_median"]
    vol_normalized = vol_normalized.fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    vol_norm_arr = vol_normalized.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if vol_norm_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits