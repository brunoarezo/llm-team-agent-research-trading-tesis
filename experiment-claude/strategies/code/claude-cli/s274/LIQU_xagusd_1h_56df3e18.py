import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bajistas": (2, 6, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "atr_n": (7, 40, "int"),
    "max_hold": (3, 30, "int"),
}


def indicators(df, n_bajistas, k_atr, atr_n, max_hold):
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

    tick_ma = volume.rolling(atr_n, min_periods=atr_n).mean()

    down_bar = close < prev_close
    down_streak = down_bar.astype(int).groupby(
        (~down_bar).cumsum()
    ).cumsum()

    seq_high = high.rolling(n_bajistas, min_periods=n_bajistas).max()
    close_n_ago = close.shift(n_bajistas)
    drop_amount = close_n_ago - close

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["tick_ma"] = tick_ma
    out["down_streak"] = down_streak
    out["drop_amount"] = drop_amount
    out["drop_in_atr"] = drop_amount / atr
    out["seq_high"] = seq_high
    out["volume"] = volume
    out["reentry"] = close - low

    return out


def generate_signals(df, n_bajistas, k_atr, atr_n, max_hold):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n_bajistas, k_atr, atr_n, max_hold)

    cond_streak = ind["down_streak"] >= n_bajistas
    cond_drop = ind["drop_in_atr"] >= k_atr
    cond_tick_contraction = ind["volume"] < ind["tick_ma"]
    cond_reentry = close > low

    valid = ind["atr"].notna() & ind["tick_ma"].notna() & ind["drop_amount"].notna()

    entries = cond_streak & cond_drop & cond_tick_contraction & cond_reentry & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    seq_high_arr = ind["seq_high"].to_numpy()

    for i in range(n):
        if in_position:
            hit_target = close_arr[i] > target if not np.isnan(target) else False
            hit_time = (i - entry_idx) >= max_hold
            if hit_target or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target = np.nan
            continue

        if entries_arr[i]:
            in_position = True
            entry_idx = i
            target = seq_high_arr[i]

    return entries, exits