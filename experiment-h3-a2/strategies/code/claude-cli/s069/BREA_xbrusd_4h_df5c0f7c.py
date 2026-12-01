import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (20, 120, "int"),
    "exit_n": (5, 40, "int"),
    "ma_len": (10, 100, "int"),
    "atr_len": (5, 30, "int"),
    "stop_atr": (1.5, 6.0, "float"),
}


def indicators(df, entry_n, exit_n, ma_len, atr_len, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    donchian_upper_entry = high.shift(1).rolling(entry_n, min_periods=entry_n).max()
    donchian_lower_exit = low.shift(1).rolling(exit_n, min_periods=exit_n).min()

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["donchian_upper_entry"] = donchian_upper_entry
    out["donchian_lower_exit"] = donchian_lower_exit
    out["ma"] = ma
    out["stop_level"] = np.nan

    return out


def generate_signals(df, entry_n, exit_n, ma_len, atr_len, stop_atr):
    ind = indicators(df, entry_n, exit_n, ma_len, atr_len, stop_atr)
    close = df["close"]

    breakout = close > ind["donchian_upper_entry"]
    trend_filter = close > ind["ma"]
    entries_raw = (breakout & trend_filter).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    atr_vals = ind["atr"].values
    lower_exit_vals = ind["donchian_lower_exit"].values
    close_vals = close.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                entries.iloc[i] = True
        else:
            stop_price = entry_price - stop_atr * atr_vals[i] if not np.isnan(atr_vals[i]) else np.nan
            channel_exit = (
                not np.isnan(lower_exit_vals[i]) and close_vals[i] < lower_exit_vals[i]
            )
            stop_hit = (not np.isnan(stop_price)) and (close_vals[i] < stop_price)

            if channel_exit or stop_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan

    return entries, exits