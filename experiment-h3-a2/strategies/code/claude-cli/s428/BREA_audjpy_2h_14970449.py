import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (10, 60, "int"),
    "thrust_mult": (0.7, 2.2, "float"),
    "close_pos_min": (0.4, 0.9, "float"),
    "regime_window": (30, 300, "int"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, atr_window, thrust_mult, close_pos_min, regime_window, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean().shift(1)

    body = close - open_
    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    regime_ma = close.rolling(window=regime_window, min_periods=regime_window).mean()

    thrust_threshold = thrust_mult * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["body"] = body
    out["close_pos"] = close_pos
    out["regime_ma"] = regime_ma
    out["thrust_threshold"] = thrust_threshold

    return out


def generate_signals(df, atr_window, thrust_mult, close_pos_min, regime_window, hold_bars):
    ind = indicators(df, atr_window, thrust_mult, close_pos_min, regime_window, hold_bars)

    close = df["close"]
    low = df["low"]

    thrust_ok = ind["body"] > ind["thrust_threshold"]
    close_pos_ok = ind["close_pos"] > close_pos_min
    regime_ok = close > ind["regime_ma"]

    valid = ind["atr"].notna() & ind["regime_ma"].notna() & ind["close_pos"].notna()

    entries = thrust_ok & close_pos_ok & regime_ok & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    low_vals = low.to_numpy()

    in_position_until = -1
    for idx in entry_idx:
        if idx <= in_position_until:
            continue
        entry_low = low_vals[idx]
        exit_i = None
        max_i = min(idx + hold_bars, n - 1)
        for j in range(idx + 1, max_i + 1):
            if close_vals[j] < entry_low:
                exit_i = j
                break
        if exit_i is None:
            exit_i = max_i
        exits.iloc[exit_i] = True
        in_position_until = exit_i

    return entries, exits