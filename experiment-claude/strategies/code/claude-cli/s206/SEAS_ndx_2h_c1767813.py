import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_entry": (0, 4, "int"),
    "ma_n": (10, 50, "int"),
    "atr_n": (5, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, dow_entry, ma_n, atr_n, k, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_pct = atr / close

    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)
    is_first_bar = day_series.ne(day_series.shift(1))

    session_open_by_day = df["open"].groupby(day).first()
    session_close_by_day = df["close"].groupby(day).last()
    session_return_by_day = session_close_by_day / session_open_by_day - 1.0
    prev_session_return_by_day = session_return_by_day.shift(1)
    prev_session_return = day_series.map(prev_session_return_by_day)

    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["prev_session_return"] = prev_session_return
    out["is_first_bar_of_day"] = is_first_bar.astype(float)
    out["dow"] = dow.astype(float)
    out["is_target_dow"] = (dow == dow_entry).astype(float)
    return out


def generate_signals(df, dow_entry, ma_n, atr_n, k, hold_bars):
    ind = indicators(df, dow_entry, ma_n, atr_n, k, hold_bars)
    close = df["close"]

    trend_ok = close > ind["ma"]
    friction_ok = ind["prev_session_return"].abs() <= (k * ind["atr_pct"])
    is_first_bar = ind["is_first_bar_of_day"].astype(bool)
    is_target_dow = ind["is_target_dow"].astype(bool)

    valid = ind["ma"].notna() & ind["prev_session_return"].notna() & ind["atr_pct"].notna()

    entries = is_first_bar & is_target_dow & trend_ok & friction_ok & valid
    entries = entries.fillna(False)

    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]

    exits_arr = np.zeros(n, dtype=bool)
    exits_arr[exit_positions] = True
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits