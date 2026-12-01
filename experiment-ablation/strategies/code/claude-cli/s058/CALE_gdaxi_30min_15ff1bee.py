import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "vol_filter": (0.5, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, atr_len, vol_filter, hold_bars, stop_atr):
    atr = _atr(df, atr_len)
    prev_bar_range = (df["high"] - df["low"]).shift(1)
    is_session_open = (df.index.hour == 9) & (df.index.minute == 0)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_bar_range"] = prev_bar_range
    out["vol_filter_threshold"] = vol_filter * atr
    out["is_session_open"] = is_session_open.astype(float)
    return out


def generate_signals(df, atr_len, vol_filter, hold_bars, stop_atr):
    ind = indicators(df, atr_len, vol_filter, hold_bars, stop_atr)
    atr = ind["atr"]
    prev_bar_range = ind["prev_bar_range"]
    is_session_open = ind["is_session_open"] > 0.5

    calm_night = prev_bar_range <= (vol_filter * atr)

    raw_entry = is_session_open & calm_night & atr.notna() & prev_bar_range.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan
    close = df["close"].values
    low = df["low"].values
    raw_entry_arr = raw_entry.values

    i = 0
    while i < n:
        if entry_idx == -1:
            if raw_entry_arr[i]:
                entries.iloc[i] = True
                entry_idx = i
                entry_price = close[i]
                entry_atr = atr.iloc[i]
        else:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = low[i] <= stop_level
            time_exit = bars_held >= hold_bars

            if hit_stop or time_exit:
                exits.iloc[i] = True
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
        i += 1

    return entries, exits