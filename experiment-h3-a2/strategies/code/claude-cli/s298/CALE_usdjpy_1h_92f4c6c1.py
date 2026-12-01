import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_viernes": (13, 19, "int"),
    "hora_lunes": (0, 5, "int"),
    "hold_bars": (6, 30, "int"),
    "stop_atr": (1.5, 4.0, "float"),
    "atr_period": (7, 21, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, hora_viernes, hora_lunes, hold_bars, stop_atr, atr_period):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    bar_return = df["close"] - df["open"]

    atr = _atr(df, atr_period)

    is_friday_window = pd.Series((dow == 4) & (hour == hora_viernes), index=idx)
    is_monday_window = pd.Series((dow == 0) & (hour == hora_lunes), index=idx)

    # última barra vista con día de semana == viernes (para cierre de viernes)
    friday_mask = pd.Series(dow == 4, index=idx)
    last_friday_close = df["close"].where(friday_mask).ffill().shift(1)

    below_last_friday = df["close"] < last_friday_close

    out = pd.DataFrame(index=idx)
    out["bar_return"] = bar_return
    out["atr"] = atr
    out["is_friday_window"] = is_friday_window.astype(float)
    out["is_monday_window"] = is_monday_window.astype(float)
    out["last_friday_close"] = last_friday_close
    out["below_last_friday"] = below_last_friday.astype(float)

    return out


def generate_signals(df, hora_viernes, hora_lunes, hold_bars, stop_atr, atr_period):
    ind = indicators(df, hora_viernes, hora_lunes, hold_bars, stop_atr, atr_period)

    friday_signal = (ind["is_friday_window"] == 1.0) & (ind["bar_return"] < 0)
    monday_signal = (ind["is_monday_window"] == 1.0) & (ind["below_last_friday"] == 1.0)

    raw_entry = (friday_signal | monday_signal).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_vals = ind["atr"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_stop = False
            if not np.isnan(stop_price):
                if close[i] <= stop_price:
                    hit_stop = True

            if hit_stop or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan
                continue

        if (not in_position) and raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close[i]
            atr_now = atr_vals[i]
            if not np.isnan(atr_now):
                stop_price = entry_price - stop_atr * atr_now
            else:
                stop_price = np.nan

    return entries, exits