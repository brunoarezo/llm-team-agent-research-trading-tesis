import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "weakness_atr": (0.1, 0.6, "float"),
    "holding_bars": (1, 4, "int"),
    "atr_len": (10, 40, "int"),
    "stop_atr": (1.5, 4.0, "float"),
}


def indicators(df, entry_dow, weakness_atr, holding_bars, atr_len, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean().shift(1)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    first_bar_of_day = dow != dow.shift(1)
    is_entry_dow = dow == int(entry_dow)
    is_first_bar_entry_dow = is_entry_dow & first_bar_of_day

    weakness = open_ - close
    weakness_threshold = weakness_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["dow"] = dow
    out["is_first_bar_entry_dow"] = is_first_bar_entry_dow.astype(int)
    out["weakness"] = weakness
    out["weakness_threshold"] = weakness_threshold
    return out


def generate_signals(df, entry_dow, weakness_atr, holding_bars, atr_len, stop_atr):
    close = df["close"]
    open_ = df["open"]
    n = len(df)

    ind = indicators(df, entry_dow, weakness_atr, holding_bars, atr_len, stop_atr)
    atr = ind["atr"]
    is_first_bar_entry_dow = ind["is_first_bar_entry_dow"].astype(bool)
    weakness = ind["weakness"]
    weakness_threshold = ind["weakness_threshold"]

    weak_open = weakness > weakness_threshold
    entry_signal = is_first_bar_entry_dow & weak_open & atr.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    entry_vals = entry_signal.values
    atr_vals = atr.values

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_close = close_vals[i]
                stop_level = entry_close - stop_atr * atr_vals[i]
        else:
            bars_held = i - entry_idx
            stop_hit = close_vals[i] < stop_level
            time_exit = bars_held >= int(holding_bars)
            if stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
                stop_level = np.nan

    return entries, exits