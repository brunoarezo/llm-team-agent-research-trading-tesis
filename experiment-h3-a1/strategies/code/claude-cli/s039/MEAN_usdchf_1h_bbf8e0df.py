import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "n_ma": (5, 40, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, atr_n, k_atr, n_ma, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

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

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    down_move = open_ - close
    ma = close.rolling(n_ma, min_periods=n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["down_move"] = down_move
    out["down_move_atr"] = down_move / atr
    out["close_pos_in_range"] = close_pos_in_range
    out["ma"] = ma
    return out


def generate_signals(df, atr_n, k_atr, n_ma, hold_bars):
    ind = indicators(df, atr_n, k_atr, n_ma, hold_bars)

    close = df["close"]

    hour = df.index.hour
    in_session = (hour >= 6) & (hour <= 15)

    prev_down_move_atr = ind["down_move_atr"].shift(1)
    prev_close_pos = ind["close_pos_in_range"].shift(1)
    prev_in_session = pd.Series(in_session, index=df.index).shift(1).fillna(False).astype(bool)

    overextended = prev_down_move_atr > k_atr
    lower_quartile = prev_close_pos <= 0.25

    entries = (overextended & lower_quartile & prev_in_session).fillna(False)

    above_ma = close > ind["ma"]

    n = len(df)
    exits = np.zeros(n, dtype=bool)
    entry_idx = np.flatnonzero(entries.to_numpy())
    above_ma_arr = above_ma.to_numpy()

    for i in entry_idx:
        max_j = min(i + hold_bars, n - 1)
        exited = False
        for j in range(i + 1, max_j + 1):
            if above_ma_arr[j]:
                exits[j] = True
                exited = True
                break
        if not exited:
            exits[max_j] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits