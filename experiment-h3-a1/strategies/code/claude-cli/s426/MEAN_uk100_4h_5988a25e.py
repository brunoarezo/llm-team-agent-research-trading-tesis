import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_bars": (2, 7, "int"),
    "ma_trend_len": (50, 250, "int"),
    "exit_bars": (2, 15, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, down_bars, ma_trend_len, exit_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_trend = close.rolling(ma_trend_len, min_periods=ma_trend_len).mean()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng  # posicion del cierre dentro del rango de la barra

    down_streak = pd.Series(0, index=df.index, dtype=float)
    streak = 0
    closes = close.values
    streak_arr = np.zeros(len(df))
    for i in range(len(df)):
        if i == 0 or np.isnan(closes[i]) or np.isnan(closes[i - 1]):
            streak = 0
        elif closes[i] < closes[i - 1]:
            streak += 1
        else:
            streak = 0
        streak_arr[i] = streak
    down_streak = pd.Series(streak_arr, index=df.index)

    prev_high_prior2 = high.shift(1).rolling(2, min_periods=2).max()

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["ma_trend"] = ma_trend
    out["close_pos"] = close_pos
    out["down_streak"] = down_streak
    out["prev_high_prior2"] = prev_high_prior2
    out["atr"] = atr
    return out


def generate_signals(df, down_bars, ma_trend_len, exit_bars, stop_atr):
    ind = indicators(df, down_bars, ma_trend_len, exit_bars, stop_atr)

    close = df["close"]

    cond_down = ind["down_streak"] >= down_bars
    cond_lowthird = ind["close_pos"] < 0.33
    cond_trend = close > ind["ma_trend"]

    entries_raw = cond_down & cond_lowthird & cond_trend
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_idx = -1
    entry_price = np.nan
    target_level = np.nan
    stop_level = np.nan

    close_vals = close.values
    entries_raw_vals = entries_raw.values
    prev_high_prior2_vals = ind["prev_high_prior2"].values
    atr_vals = ind["atr"].values

    for i in range(n):
        if in_pos:
            bars_since = i - entry_idx
            exit_now = False

            if not np.isnan(target_level) and close_vals[i] > target_level:
                exit_now = True
            if bars_since >= exit_bars:
                exit_now = True
            if not np.isnan(stop_level) and close_vals[i] < stop_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_pos = False
                entry_idx = -1
                target_level = np.nan
                stop_level = np.nan
        else:
            if entries_raw_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_pos = True
                entry_idx = i
                entry_price = close_vals[i]
                target_level = prev_high_prior2_vals[i]
                stop_level = entry_price - stop_atr * atr_vals[i]

    return entries, exits