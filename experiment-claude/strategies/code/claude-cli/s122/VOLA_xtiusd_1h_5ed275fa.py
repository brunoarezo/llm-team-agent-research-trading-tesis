import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_n": (5, 40, "int"),
    "close_pos": (0.5, 0.9, "float"),
    "dev_mult": (0.5, 3.0, "float"),
    "ma_n": (10, 60, "int"),
    "stop_mult": (0.5, 4.0, "float"),
}


def indicators(df, break_n, close_pos, dev_mult, ma_n, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    rolling_low = low.rolling(window=break_n, min_periods=break_n).min()
    is_swing_low = low <= rolling_low

    bar_range = high - low
    close_position = (close - low) / bar_range.replace(0, np.nan)

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    deviation = (ma - close) / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_low"] = rolling_low
    out["is_swing_low"] = is_swing_low
    out["bar_range"] = bar_range
    out["close_position"] = close_position
    out["ma"] = ma
    out["deviation"] = deviation

    return out


def generate_signals(df, break_n, close_pos, dev_mult, ma_n, stop_mult):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, break_n, close_pos, dev_mult, ma_n, stop_mult)

    valid_range = ind["bar_range"] > 0

    entry_cond = (
        ind["is_swing_low"]
        & valid_range
        & (ind["close_position"] > close_pos)
        & (ind["deviation"] > dev_mult)
    )
    entry_cond = entry_cond.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    bars_held = 0

    idx = df.index
    n = len(idx)

    for i in range(n):
        if not in_position:
            if entry_cond.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_low = low.iloc[i]
                bars_held = 0
        else:
            bars_held += 1
            atr_val = ind["atr"].iloc[i]
            ma_val = ind["ma"].iloc[i]
            c = close.iloc[i]

            target_hit = pd.notna(ma_val) and c >= ma_val
            stop_hit = pd.notna(atr_val) and c < (entry_low - stop_mult * atr_val)
            time_hit = bars_held >= 60

            if target_hit or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                bars_held = 0

    return entries, exits