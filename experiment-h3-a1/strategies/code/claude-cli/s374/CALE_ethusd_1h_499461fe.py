import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 2, "int"),
    "entry_hour": (0, 23, "int"),
    "sma_slow": (50, 300, "int"),
    "weekend_cap": (0.01, 0.15, "float"),
    "hold_bars": (6, 72, "int"),
}


def indicators(df, entry_dow, entry_hour, sma_slow, weekend_cap, hold_bars):
    close = df["close"]

    sma = close.rolling(sma_slow, min_periods=sma_slow).mean()

    dow = df.index.dayofweek
    hour = df.index.hour

    is_sunday = pd.Series(dow == 6, index=df.index)
    is_friday = pd.Series(dow == 4, index=df.index)

    # Último cierre de domingo y de viernes conocidos, propagados hacia
    # adelante (solo con información ya materializada, sin mirar al futuro).
    sunday_close = close.where(is_sunday).ffill()
    friday_close = close.where(is_friday).ffill()

    weekend_return = (sunday_close - friday_close) / friday_close

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma
    out["weekend_return"] = weekend_return
    out["dow"] = dow
    out["hour"] = hour
    out["above_sma"] = close > sma
    return out


def generate_signals(df, entry_dow, entry_hour, sma_slow, weekend_cap, hold_bars):
    close = df["close"]
    ind = indicators(df, entry_dow, entry_hour, sma_slow, weekend_cap, hold_bars)

    sma = ind["sma_slow"]
    weekend_return = ind["weekend_return"]
    dow = ind["dow"]
    hour = ind["hour"]

    is_slot = (dow == entry_dow) & (hour == entry_hour)
    trend_ok = close > sma
    weekend_ok = weekend_return.abs() <= weekend_cap

    entry_signal = is_slot & trend_ok & weekend_ok & sma.notna() & weekend_return.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = entry_signal.values
    close_vals = close.values
    sma_vals = sma.values
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            breach = not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]
            if bars_in_trade >= hold_bars or breach:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        elif entry_vals[i]:
            entries_arr[i] = True
            in_position = True
            bars_in_trade = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits