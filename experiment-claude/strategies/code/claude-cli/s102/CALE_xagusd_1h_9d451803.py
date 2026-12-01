import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (4, 11, "int"),
    "ventana": (1, 6, "int"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 20, "int"),
    "atr_mult": (0.5, 3.0, "float"),
}


def indicators(df, hora_ini, ventana, atr_n, hold_bars, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    min_p = max(atr_n * 2, 50)
    atr_pctl30 = atr.rolling(500, min_periods=min_p).quantile(0.30)

    hour = df.index.hour
    dow = df.index.dayofweek

    hour_in_window = pd.Series(
        (hour >= hora_ini) & (hour < hora_ini + ventana), index=df.index
    )
    day_ok = pd.Series(np.isin(dow, [0, 1]), index=df.index)
    vol_ok = (atr > atr_pctl30).fillna(False)

    candidate_entry = hour_in_window & day_ok & vol_ok

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_pctl30"] = atr_pctl30
    out["hour_in_window"] = hour_in_window
    out["day_ok"] = day_ok
    out["vol_ok"] = vol_ok
    out["candidate_entry"] = candidate_entry
    return out


def generate_signals(df, hora_ini, ventana, atr_n, hold_bars, atr_mult):
    ind = indicators(df, hora_ini, ventana, atr_n, hold_bars, atr_mult)

    candidate = ind["candidate_entry"].to_numpy()
    atr = ind["atr"].to_numpy()
    close = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_since_entry = 0

    for i in range(n):
        if not in_pos:
            if candidate[i] and not np.isnan(atr[i]):
                in_pos = True
                entries[i] = True
                entry_price = close[i]
                entry_atr = atr[i]
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            tp_hit = (not np.isnan(entry_atr)) and (
                close[i] > entry_price + atr_mult * entry_atr
            )
            time_hit = bars_since_entry >= hold_bars
            if tp_hit or time_hit:
                exits[i] = True
                in_pos = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_since_entry = 0

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )