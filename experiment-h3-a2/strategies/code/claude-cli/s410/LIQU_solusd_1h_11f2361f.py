import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 8, "int"),
    "drop_k": (1.0, 3.5, "float"),
    "atr_window": (10, 100, "int"),
    "act_pct": (20, 70, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, drop_bars, drop_k, atr_window, act_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    close_drop_ago = close.shift(drop_bars)
    price_move = close - close_drop_ago

    vol_sum_window = volume.rolling(drop_bars, min_periods=drop_bars).sum()

    rank_window = 250
    act_rank = vol_sum_window.rolling(rank_window, min_periods=atr_window).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    drop_threshold = -drop_k * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["price_move"] = price_move
    out["drop_threshold"] = drop_threshold
    out["vol_sum_window"] = vol_sum_window
    out["act_rank_pct"] = act_rank * 100.0
    out["close_drop_ago"] = close_drop_ago
    return out


def generate_signals(df, drop_bars, drop_k, atr_window, act_pct, hold_bars):
    ind = indicators(df, drop_bars, drop_k, atr_window, act_pct, hold_bars)
    close = df["close"]

    deep_drop = ind["price_move"] <= ind["drop_threshold"]
    low_activity = ind["act_rank_pct"] <= act_pct

    valid = ind["atr"].notna() & ind["close_drop_ago"].notna() & ind["act_rank_pct"].notna()

    entries = deep_drop & low_activity & valid
    entries = entries.fillna(False)

    recovery_target = ind["close_drop_ago"] + (ind["price_move"].abs() / 2.0)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    recovery_vals = recovery_target.to_numpy()

    in_position = False
    position_entry_i = -1
    position_target = np.nan

    for i in range(n):
        if not in_position:
            if entries.iloc[i]:
                in_position = True
                position_entry_i = i
                position_target = recovery_vals[i]
        else:
            bars_held = i - position_entry_i
            hit_recovery = close_vals[i] >= position_target
            hit_hold = bars_held >= hold_bars
            if hit_recovery or hit_hold:
                exits.iloc[i] = True
                in_position = False
                position_entry_i = -1
                position_target = np.nan

    return entries, exits