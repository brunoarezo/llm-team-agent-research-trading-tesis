import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "n_bajadas": (2, 5, "int"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, ma_len, n_bajadas, hold_max):
    close = df["close"]

    ma = close.rolling(ma_len).mean()
    min_prev_ma = close.shift(1).rolling(ma_len).min()

    down_day = close < close.shift(1)
    consec_down = down_day.astype(int).groupby(
        (~down_day).cumsum()
    ).cumsum()

    max_prev_n = close.shift(1).rolling(n_bajadas + 1).max()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["min_prev_ma"] = min_prev_ma
    out["consec_down"] = consec_down
    out["max_prev_n"] = max_prev_n
    out["close"] = close
    return out


def generate_signals(df, ma_len, n_bajadas, hold_max):
    close = df["close"]
    ind = indicators(df, ma_len, n_bajadas, hold_max)

    ma = ind["ma"]
    min_prev_ma = ind["min_prev_ma"]
    consec_down = ind["consec_down"]
    max_prev_n = ind["max_prev_n"]

    trend_intact = close > ma
    enough_downs = consec_down >= n_bajadas
    above_prior_low = close > min_prev_ma

    entries = (trend_intact & enough_downs & above_prior_low).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()
    max_prev_n_vals = max_prev_n.to_numpy()

    in_position_until = -1

    for i in entry_idx:
        if i <= in_position_until:
            continue

        target = max_prev_n_vals[i]
        entry_bar = i
        exit_i = None

        j = i + 1
        while j < n:
            bars_held = j - entry_bar
            below_target_cross = (not np.isnan(target)) and close_vals[j] > target
            below_ma = (not np.isnan(ma_vals[j])) and close_vals[j] < ma_vals[j]
            timed_out = bars_held >= hold_max

            if below_target_cross or below_ma or timed_out:
                exit_i = j
                break
            j += 1

        if exit_i is None:
            exit_i = n - 1

        exits.iloc[exit_i] = True
        in_position_until = exit_i

    entries = entries & (~pd.Series(
        [i <= in_position_until and i != entry_bar for i in range(n)],
        index=df.index
    )) if False else entries

    return entries, exits