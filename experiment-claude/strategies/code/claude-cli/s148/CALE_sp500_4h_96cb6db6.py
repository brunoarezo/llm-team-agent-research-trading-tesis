import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),
    "atr_n": (5, 30, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, ma_n, atr_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    last_session_hour = int(hour.max()) if len(hour) > 0 else 0

    is_thu_close = (weekday == 3) & (hour == last_session_hour)
    is_fri_close = (weekday == 4) & (hour == last_session_hour)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["true_range"] = tr
    out["weekday"] = weekday
    out["is_thu_close"] = is_thu_close.astype(int)
    out["is_fri_close"] = is_fri_close.astype(int)
    out["regime_ok"] = (close > sma).astype(int)

    return out


def generate_signals(df, ma_n, atr_n, stop_atr):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ma_n, atr_n, stop_atr)
    sma = ind["sma"]
    atr = ind["atr"]
    is_thu_close = ind["is_thu_close"].astype(bool)
    is_fri_close = ind["is_fri_close"].astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    sma_vals = sma.to_numpy()
    atr_vals = atr.to_numpy()
    thu_vals = is_thu_close.to_numpy()
    fri_vals = is_fri_close.to_numpy()

    for i in range(n):
        if in_position:
            stop_breached = False
            if not np.isnan(entry_atr):
                stop_level = entry_price - stop_atr * entry_atr
                if low_vals[i] <= stop_level:
                    stop_breached = True

            if fri_vals[i] or stop_breached:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and thu_vals[i]:
            if not np.isnan(sma_vals[i]) and not np.isnan(atr_vals[i]):
                if close_vals[i] > sma_vals[i]:
                    entries[i] = True
                    in_position = True
                    entry_price = close_vals[i]
                    entry_atr = atr_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits