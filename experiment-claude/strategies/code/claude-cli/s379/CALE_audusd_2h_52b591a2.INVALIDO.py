import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 22, "int"),
    "trend_bars": (3, 20, "int"),
    "drawdown_pct": (0.5, 5.0, "float"),
    "hold_bars": (2, 12, "int"),
    "stop_pct": (0.5, 5.0, "float"),
}


def indicators(df, entry_hour, trend_bars, drawdown_pct, hold_bars, stop_pct):
    close = df["close"]

    trend_return = close.pct_change(trend_bars) * 100.0

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_wednesday = (weekday == 2).astype(int)
    is_entry_hour = (hour == entry_hour).astype(int)

    out = pd.DataFrame(index=df.index)
    out["trend_return_pct"] = trend_return
    out["weekday"] = weekday
    out["hour"] = hour
    out["is_wednesday"] = is_wednesday
    out["is_entry_hour"] = is_entry_hour
    return out


def generate_signals(df, entry_hour, trend_bars, drawdown_pct, hold_bars, stop_pct):
    close = df["close"]
    n = len(df)

    trend_return = close.pct_change(trend_bars) * 100.0

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_wednesday = weekday == 2
    is_entry_hour = hour == entry_hour
    not_crashing = trend_return > -drawdown_pct

    entries = (is_wednesday & is_entry_hour & not_crashing).fillna(False)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if entry_idx == -1 and entries_arr[i]:
            entry_idx = i
            entry_price = close_arr[i]
            continue

        if entry_idx != -1:
            bars_held = i - entry_idx
            ret_from_entry = (close_arr[i] / entry_price - 1.0) * 100.0

            hit_time = bars_held >= hold_bars
            hit_stop = ret_from_entry < -stop_pct

            if hit_time or hit_stop:
                exits_arr[i] = True
                entry_idx = -1
                entry_price = np.nan
                # permitir reentrada en la misma barra si vuelve a disparar
                if entries_arr[i]:
                    entry_idx = i
                    entry_price = close_arr[i]
                    exits_arr[i] = False

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits