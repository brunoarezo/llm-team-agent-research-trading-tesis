import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_bars": (2, 5, "int"),
    "drop_atr": (0.5, 2.5, "float"),
    "vol_ratio": (1.0, 2.5, "float"),
    "exit_bars": (2, 10, "int"),
}


def indicators(df, down_bars, drop_atr, vol_ratio, exit_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(20, min_periods=20).mean()

    is_down = close < prev_close
    consecutive_down = is_down.astype(int).groupby(
        (~is_down).cumsum()
    ).cumsum()

    rolling_high_drop = close.rolling(down_bars, min_periods=down_bars).max()
    drop_amount = rolling_high_drop - close
    drop_in_atr = drop_amount / atr

    vol_avg20 = volume.rolling(20, min_periods=20).mean()
    vol_window_avg = volume.rolling(down_bars, min_periods=down_bars).mean()
    vol_ratio_value = vol_window_avg / vol_avg20

    down_bar_high = high.rolling(down_bars, min_periods=down_bars).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["consecutive_down"] = consecutive_down
    out["drop_in_atr"] = drop_in_atr
    out["vol_ratio_value"] = vol_ratio_value
    out["down_bar_high"] = down_bar_high
    return out


def generate_signals(df, down_bars, drop_atr, vol_ratio, exit_bars):
    ind = indicators(df, down_bars, drop_atr, vol_ratio, exit_bars)
    close = df["close"]

    cond_down = ind["consecutive_down"] >= down_bars
    cond_drop = ind["drop_in_atr"] >= drop_atr
    cond_vol = ind["vol_ratio_value"] >= vol_ratio

    entries = (cond_down & cond_drop & cond_vol).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    swing_high = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    swing_high_arr = ind["down_bar_high"].to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            price_above_high = (
                not np.isnan(swing_high) and close_arr[i] > swing_high
            )
            if price_above_high or bars_held >= exit_bars:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                swing_high = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            swing_high = swing_high_arr[i]

    return entries, exits