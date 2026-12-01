import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pen_atr": (0.0, 0.5, "float"),
    "tp_atr": (1.0, 3.0, "float"),
    "stop_atr": (0.5, 2.0, "float"),
    "hold_max": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, pen_atr, tp_atr, stop_atr, hold_max):
    out = pd.DataFrame(index=df.index)

    dates = df.index.normalize()
    daily_high = df["high"].groupby(dates).max()
    pdh_daily = daily_high.shift(1)
    pdh = pdh_daily.reindex(dates).to_numpy()
    out["pdh_prev"] = pd.Series(pdh, index=df.index)

    tr = _true_range(df)
    atr14 = tr.rolling(window=14, min_periods=14).mean()
    out["atr14_shifted"] = atr14.shift(1)

    out["threshold"] = out["pdh_prev"] + pen_atr * out["atr14_shifted"]
    out["close"] = df["close"]

    return out


def generate_signals(df, pen_atr, tp_atr, stop_atr, hold_max):
    ind = indicators(df, pen_atr, tp_atr, stop_atr, hold_max)

    hours = df.index.hour
    hour_ok = pd.Series(hours, index=df.index).isin([16, 20])

    valid = ind["pdh_prev"].notna() & ind["atr14_shifted"].notna()
    raw_entry = hour_ok & valid & (ind["close"] > ind["threshold"])

    n = len(df)
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    atr_shifted = ind["atr14_shifted"].to_numpy()
    hour_arr = hours.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan
    tp_level = np.nan
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
                entry_atr = atr_shifted[i]
                tp_level = entry_price + tp_atr * entry_atr
                stop_level = entry_price - stop_atr * entry_atr
        else:
            bars_held = i - entry_idx
            hit_tp = high[i] >= tp_level
            hit_stop = low[i] <= stop_level
            hit_hold = bars_held >= hold_max

            if hit_tp or hit_stop or hit_hold:
                if hour_arr[i] == 0:
                    # buscar la barra de 04:00 siguiente para salir
                    j = i + 1
                    while j < n and hour_arr[j] != 4:
                        j += 1
                    if j < n:
                        exits[j] = True
                    else:
                        exits[n - 1] = True
                    in_position = False
                else:
                    exits[i] = True
                    in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits