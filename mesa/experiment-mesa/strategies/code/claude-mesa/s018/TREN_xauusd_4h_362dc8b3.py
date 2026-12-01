import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (15, 70, "int"),
    "er_min": (0.2, 0.6, "float"),
    "stop_atr": (1.0, 4.0, "float"),
    "hold_max": (6, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n, er_min, stop_atr, hold_max):
    close = df["close"]

    net_change = (close - close.shift(n)).abs()
    step_change = (close - close.shift(1)).abs()
    sum_steps = step_change.rolling(window=n).sum()

    er = net_change / sum_steps.replace(0.0, np.nan)
    er = er.fillna(0.0)

    tr = _true_range(df)
    atr50 = tr.rolling(window=50).mean()

    trend_up = close > close.shift(n)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["close_shift_n"] = close.shift(n)
    out["er"] = er
    out["atr50"] = atr50
    out["trend_up"] = trend_up
    return out


def generate_signals(df, n, er_min, stop_atr, hold_max):
    ind = indicators(df, n, er_min, stop_atr, hold_max)

    close = df["close"]
    hour = pd.Series(df.index, index=df.index).dt.hour
    allowed_hour = hour.isin([4, 8, 12, 16, 20])

    er = ind["er"]
    trend_up = ind["trend_up"]
    atr50 = ind["atr50"]
    close_shift_n = ind["close_shift_n"]

    entry_cond = allowed_hour & trend_up & (er >= er_min)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_atr = np.nan
    highest_close = -np.inf
    bars_held = 0

    entry_cond_arr = entry_cond.to_numpy()
    allowed_hour_arr = allowed_hour.to_numpy()
    close_arr = close.to_numpy()
    close_shift_n_arr = close_shift_n.to_numpy()
    atr50_arr = atr50.to_numpy()

    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            if close_arr[i] > highest_close:
                highest_close = close_arr[i]

            if allowed_hour_arr[i]:
                cond_stop = (not np.isnan(entry_atr)) and (
                    close_arr[i] < highest_close - stop_atr * entry_atr
                )
                cond_trend_lost = (not np.isnan(close_shift_n_arr[i])) and (
                    close_arr[i] < close_shift_n_arr[i]
                )
                cond_time = bars_held >= hold_max

                if cond_stop or cond_trend_lost or cond_time:
                    exits_arr[i] = True
                    in_position = False
                    entry_idx = -1
                    entry_atr = np.nan
                    highest_close = -np.inf
                    bars_held = 0
        else:
            if entry_cond_arr[i] and not np.isnan(atr50_arr[i]):
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_atr = atr50_arr[i]
                highest_close = close_arr[i]
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits