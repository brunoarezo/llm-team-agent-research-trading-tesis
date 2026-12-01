import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (10, 40, "int"),
    "drop_atr": (1.0, 3.5, "float"),
    "high_window": (15, 60, "int"),
    "ma_filter": (80, 320, "int"),
    "max_hold_bars": (10, 50, "int"),
}


def indicators(df, atr_window, drop_atr, high_window, ma_filter, max_hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_filter = close.rolling(ma_filter, min_periods=ma_filter).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    prior_high_max = high.rolling(high_window, min_periods=high_window).max().shift(1)

    drop_threshold = prior_high_max - drop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma_filter"] = sma_filter
    out["atr"] = atr
    out["prior_high_max"] = prior_high_max
    out["drop_threshold"] = drop_threshold
    out["regime_ok"] = close > sma_filter
    out["drop_ok"] = close <= drop_threshold
    out["absorption_ok"] = close > df["open"]
    return out


def generate_signals(df, atr_window, drop_atr, high_window, ma_filter, max_hold_bars):
    close = df["close"]
    ind = indicators(df, atr_window, drop_atr, high_window, ma_filter, max_hold_bars)

    valid = ind["sma_filter"].notna() & ind["atr"].notna() & ind["prior_high_max"].notna()

    entry_signal = valid & ind["regime_ok"] & ind["drop_ok"] & ind["absorption_ok"]
    regime_exit_signal = close < ind["sma_filter"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_sig = entry_signal.to_numpy()
    regime_exit = regime_exit_signal.to_numpy()
    target_level = ind["prior_high_max"].to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    bars_in_trade = 0
    recovery_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False

            if close_arr[i] >= recovery_level:
                exit_now = True
            elif regime_exit[i]:
                exit_now = True
            elif bars_in_trade >= max_hold_bars:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                recovery_level = np.nan
        else:
            if entry_sig[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                recovery_level = target_level[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits