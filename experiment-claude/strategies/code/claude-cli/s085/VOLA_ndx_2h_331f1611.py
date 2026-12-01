import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 30, "int"),
    "k_ret": (2, 12, "int"),
    "m_mult": (0.8, 3.5, "float"),
    "hold_max": (3, 25, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n_atr, min_periods=n_atr).mean()


def indicators(df, n_atr, k_ret, m_mult, hold_max):
    atr = _atr(df, n_atr)
    k_return = df["close"] - df["close"].shift(k_ret)
    drop_threshold = -m_mult * atr

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_position = (df["close"] - df["low"]) / rng

    k_high = df["high"].rolling(k_ret, min_periods=k_ret).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["k_return"] = k_return
    out["drop_threshold"] = drop_threshold
    out["close_position"] = close_position
    out["k_high_prev"] = k_high
    return out


def generate_signals(df, n_atr, k_ret, m_mult, hold_max):
    ind = indicators(df, n_atr, k_ret, m_mult, hold_max)

    panic_drop = ind["k_return"] < ind["drop_threshold"]
    lower_third = ind["close_position"] <= (1.0 / 3.0)

    entries = (panic_drop & lower_third).fillna(False)

    exit_target = ind["k_high_prev"]
    price_exit = (df["close"] > exit_target).fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_trade = 0
    entry_target = np.nan

    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    target_arr = exit_target.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            hit_target = (not np.isnan(entry_target)) and (close_arr[i] > entry_target)
            if hit_target or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_target = np.nan
                bars_in_trade = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_trade = 0
            entry_target = target_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits