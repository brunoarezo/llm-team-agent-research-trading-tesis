import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (10, 40, "int"),
    "drop_atr": (1.0, 3.5, "float"),
    "exit_ema": (5, 35, "int"),
    "max_hold": (6, 24, "int"),
    "atr_len": (10, 50, "int"),
}


def indicators(df, lookback_bars, drop_atr, exit_ema, max_hold, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    roll_min_close = close.rolling(lookback_bars, min_periods=lookback_bars).min()
    roll_max_high = high.rolling(lookback_bars, min_periods=lookback_bars).max()

    is_lookback_min = (close <= roll_min_close)

    drop_pct = (roll_max_high - close) / roll_max_high * 100.0
    atr_pct = (atr / close) * 100.0
    drop_threshold_pct = drop_atr * atr_pct

    ema_exit = close.ewm(span=exit_ema, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["roll_min_close"] = roll_min_close
    out["roll_max_high"] = roll_max_high
    out["drop_pct"] = drop_pct
    out["drop_threshold_pct"] = drop_threshold_pct
    out["is_lookback_min"] = is_lookback_min.astype(float)
    out["ema_exit"] = ema_exit
    return out


def generate_signals(df, lookback_bars, drop_atr, exit_ema, max_hold, atr_len):
    ind = indicators(df, lookback_bars, drop_atr, exit_ema, max_hold, atr_len)

    close = df["close"]

    entry_condition = (
        (ind["is_lookback_min"] > 0.5)
        & (ind["drop_pct"] > ind["drop_threshold_pct"])
        & ind["atr"].notna()
        & ind["drop_pct"].notna()
    )

    entries = entry_condition.copy()
    entries.iloc[:] = False

    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    entry_vals = entry_condition.to_numpy()
    close_vals = close.to_numpy()
    ema_vals = ind["ema_exit"].to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    n = len(df)
    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            exit_now = False
            if not np.isnan(ema_vals[i]) and close_vals[i] > ema_vals[i]:
                exit_now = True
            elif bars_held >= max_hold:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits