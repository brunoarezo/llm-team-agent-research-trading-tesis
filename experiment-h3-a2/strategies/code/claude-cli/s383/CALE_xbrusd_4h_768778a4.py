import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "n_media": (10, 60, "int"),
    "vol_max": (0.8, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, dia_semana, n_media, vol_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(n_media, min_periods=n_media).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr30 = tr.rolling(30, min_periods=30).mean()
    atr_median150 = atr30.rolling(150, min_periods=150).median()

    weekday = pd.Series(df.index.dayofweek, index=df.index)

    is_first_bar_of_day = weekday != weekday.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr30"] = atr30
    out["atr_median150"] = atr_median150
    out["weekday"] = weekday
    out["is_first_bar_of_day"] = is_first_bar_of_day
    return out


def generate_signals(df, dia_semana, n_media, vol_max, hold_bars):
    ind = indicators(df, dia_semana, n_media, vol_max, hold_bars)
    close = df["close"]

    sma_prev = ind["sma"].shift(1)
    close_prev = close.shift(1)
    atr30_prev = ind["atr30"].shift(1)
    atr_median150_prev = ind["atr_median150"].shift(1)
    weekday_prev = ind["weekday"].shift(1)
    is_first_bar_prev = ind["is_first_bar_of_day"].shift(1)

    trend_ok = close_prev > sma_prev
    vol_ok = atr30_prev < (vol_max * atr_median150_prev)
    day_ok = weekday_prev == dia_semana

    entries = (
        is_first_bar_prev.fillna(False)
        & day_ok.fillna(False)
        & trend_ok.fillna(False)
        & vol_ok.fillna(False)
    )
    entries = entries.astype(bool)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = np.zeros(n, dtype=bool)
    for i in entry_idx:
        exit_i = i + hold_bars
        if exit_i < n:
            exits[exit_i] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits