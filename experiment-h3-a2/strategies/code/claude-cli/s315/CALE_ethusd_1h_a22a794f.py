import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fri_hour": (12, 23, "int"),
    "mon_hour": (0, 11, "int"),
    "trend_n": (20, 200, "int"),
    "stop_k": (1.0, 5.0, "float"),
}


def indicators(df, fri_hour, mon_hour, trend_n, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr24 = true_range.rolling(24, min_periods=24).mean()

    is_friday = df.index.dayofweek == 4
    is_monday = df.index.dayofweek == 0
    is_fri_hour = is_friday & (df.index.hour == fri_hour)
    is_mon_hour = is_monday & (df.index.hour == mon_hour)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr24"] = atr24
    out["is_fri_entry_bar"] = is_fri_hour
    out["is_mon_exit_bar"] = is_mon_hour
    out["above_trend"] = close > sma_trend
    return out


def generate_signals(df, fri_hour, mon_hour, trend_n, stop_k):
    close = df["close"]
    ind = indicators(df, fri_hour, mon_hour, trend_n, stop_k)

    entries = ind["is_fri_entry_bar"] & ind["above_trend"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    entries_arr = entries.to_numpy()
    mon_exit_arr = ind["is_mon_exit_bar"].to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr24"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            loss = entry_price - close_arr[i]
            stop_hit = (
                not np.isnan(entry_atr)
                and not np.isnan(loss)
                and loss > stop_k * entry_atr
            )
            time_exit = mon_exit_arr[i]

            if stop_hit or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                # allow re-entry same bar if it's also a friday entry bar,
                # though fri and mon hours never coincide in practice
                if entries_arr[i] and not time_exit:
                    in_position = True
                    entry_price = close_arr[i]
                    entry_atr = atr_arr[i]
            continue

        if entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits