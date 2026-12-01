import pandas as pd
import numpy as np

PARAM_SPACE = {
    "release_hour": (10, 18, "int"),
    "drop_atr": (0.5, 2.5, "float"),
    "hold_bars": (1, 10, "int"),
    "atr_len": (10, 35, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, release_hour, drop_atr, hold_bars, atr_len):
    atr = _atr(df, atr_len)
    prev_close = df["close"].shift(1)
    bar_return = df["close"] - prev_close

    is_wednesday = df.index.weekday == 2
    is_release_hour = df.index.hour == release_hour

    threshold = -drop_atr * atr
    drop_signal = bar_return < threshold

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["threshold"] = threshold
    out["is_wednesday"] = is_wednesday
    out["is_release_hour"] = is_release_hour
    out["drop_signal"] = drop_signal
    out["prev_close"] = prev_close
    return out


def generate_signals(df, release_hour, drop_atr, hold_bars, atr_len):
    ind = indicators(df, release_hour, drop_atr, hold_bars, atr_len)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_wed = ind["is_wednesday"].to_numpy()
    is_hour = ind["is_release_hour"].to_numpy()
    drop_sig = ind["drop_signal"].to_numpy()
    close = df["close"].to_numpy()
    prev_close_release = ind["prev_close"].to_numpy()
    idx = df.index

    entry_candidate = is_wed & is_hour & drop_sig

    in_position = False
    entry_i = -1
    target_close = np.nan
    entry_day = None

    for i in range(n):
        if not in_position:
            if entry_candidate[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                target_close = prev_close_release[i]
                entry_day = idx[i].date()
        else:
            bars_held = i - entry_i
            # next day boundary: force close at end of session the day after entry day
            cur_date = idx[i].date()
            days_elapsed = (cur_date - entry_day).days

            recovered = (not np.isnan(target_close)) and close[i] >= target_close
            time_stop = bars_held >= hold_bars
            forced_close = False

            # determine if this is the last bar of the day following entry day
            if days_elapsed >= 1:
                if i == n - 1:
                    forced_close = True
                else:
                    next_date = idx[i + 1].date()
                    if next_date != cur_date:
                        forced_close = True
                    if days_elapsed > 1:
                        forced_close = True

            if recovered or time_stop or forced_close:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                target_close = np.nan
                entry_day = None

    return entries, exits