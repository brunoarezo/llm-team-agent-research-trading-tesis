import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 22, "int"),
    "hora_salida": (6, 14, "int"),
    "ret_n": (2, 12, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, hora_entrada, hora_salida, ret_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    ret_signal = close - close.shift(ret_n)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["weekday"] = weekday
    out["hour"] = hour
    out["ret_signal"] = ret_signal
    out["atr"] = atr
    return out


def generate_signals(df, hora_entrada, hora_salida, ret_n, stop_atr):
    close = df["close"]
    ind = indicators(df, hora_entrada, hora_salida, ret_n, stop_atr)

    weekday = ind["weekday"]
    hour = ind["hour"]
    ret_signal = ind["ret_signal"]
    atr = ind["atr"]

    is_friday_entry_bar = (weekday == 4) & (hour == hora_entrada)
    is_monday_exit_bar = (weekday == 0) & (hour == hora_salida)

    ret_ok = (ret_signal <= 0).fillna(False)

    entries = (is_friday_entry_bar & ret_ok).fillna(False)
    entries = entries.astype(bool)

    scheduled_exit = is_monday_exit_bar.fillna(False).astype(bool)

    n = len(close)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    atr_at_entry = np.nan

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()
    entries_vals = entries.to_numpy()
    scheduled_exit_vals = scheduled_exit.to_numpy()

    for i in range(n):
        if in_position:
            price = close_vals[i]
            stop_hit = False
            if not np.isnan(atr_at_entry) and not np.isnan(entry_price):
                stop_level = entry_price - stop_atr * atr_at_entry
                if price <= stop_level:
                    stop_hit = True

            if scheduled_exit_vals[i] or stop_hit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                atr_at_entry = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                atr_at_entry = atr_vals[i]

    exits = pd.Series(exits, index=df.index)

    return entries, exits