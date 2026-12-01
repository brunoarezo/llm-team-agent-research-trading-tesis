import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_viernes": (19, 22, "int"),
    "hora_domingo": (16, 21, "int"),
    "n_conc": (2, 12, "int"),
    "hold_bars": (24, 60, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, hora_viernes, hora_domingo, n_conc, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    conc_ret = close.pct_change(n_conc)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr24 = tr.rolling(24, min_periods=24).mean()

    dow = df.index.dayofweek
    hour = df.index.hour

    is_friday = pd.Series(dow == 4, index=df.index)
    is_sunday = pd.Series(dow == 6, index=df.index)

    friday_window = is_friday & (hour >= hora_viernes)
    sunday_window = is_sunday & (hour >= hora_domingo)

    out = pd.DataFrame(index=df.index)
    out["conc_ret"] = conc_ret
    out["atr24"] = atr24
    out["friday_window"] = friday_window
    out["sunday_window"] = sunday_window
    out["dow"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, hora_viernes, hora_domingo, n_conc, hold_bars, stop_atr):
    ind = indicators(df, hora_viernes, hora_domingo, n_conc, hold_bars, stop_atr)

    close = df["close"]
    n = len(df)

    concession = ind["conc_ret"] < 0
    weekly_trigger = ind["friday_window"] & concession
    weekend_trigger = ind["sunday_window"] & concession

    # Solo una entrada por corte (viernes / domingo): tomar la primera barra
    # de cada ventana consecutiva que cumpla la condicion.
    def first_in_window(window_mask, cond_mask):
        cond = window_mask & cond_mask
        cond_arr = cond.to_numpy()
        window_arr = window_mask.to_numpy()
        result = np.zeros(n, dtype=bool)
        already_fired = False
        prev_in_window = False
        for i in range(n):
            if window_arr[i] and not prev_in_window:
                already_fired = False
            if window_arr[i] and cond_arr[i] and not already_fired:
                result[i] = True
                already_fired = True
            prev_in_window = window_arr[i]
        return pd.Series(result, index=df.index)

    entries_weekly = first_in_window(ind["friday_window"], concession)
    entries_weekend = first_in_window(ind["sunday_window"], concession)

    entries = entries_weekly | entries_weekend

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr24"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    active = False
    entry_idx = -1
    entry_price = np.nan
    stop_level = np.nan

    for i in range(n):
        if active:
            if not np.isnan(stop_level) and close_arr[i] < stop_level:
                exits_arr[i] = True
                active = False
            elif i - entry_idx >= hold_bars:
                exits_arr[i] = True
                active = False

        if entries_arr[i] and not active:
            active = True
            entry_idx = i
            entry_price = close_arr[i]
            atr_val = atr_arr[i]
            if not np.isnan(atr_val):
                stop_level = entry_price - stop_atr * atr_val
            else:
                stop_level = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits