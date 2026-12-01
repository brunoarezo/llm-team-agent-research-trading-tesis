import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (5, 30, "int"),
    "week_thresh": (0.0, 2.0, "float"),
    "hold_bars": (2, 15, "int"),
    "stop_pct": (0.5, 5.0, "float"),
}


def _weekly_context(df, ma_n):
    close = df["close"]
    idx = df.index

    dayofweek = idx.dayofweek  # Monday=0 ... Sunday=6
    hour = idx.hour
    last_hour = int(hour.max())  # última hora del grid horario de 4h (estructural, no precio)

    iso = idx.isocalendar()
    week_id = iso["year"].astype(int) * 100 + iso["week"].astype(int)

    monday_last_mask = (dayofweek == 0) & (hour == last_hour)
    thursday_last_mask = (dayofweek == 3) & (hour == last_hour)

    monday_last_close = pd.Series(np.where(monday_last_mask, close, np.nan), index=idx)
    # ffill causal dentro de cada semana: solo propaga hacia adelante el último cierre
    # de lunes ya observado, nunca usa datos futuros.
    monday_last_close_ffill = monday_last_close.groupby(week_id).ffill()

    weekly_return = close / monday_last_close_ffill - 1.0
    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    return thursday_last_mask, weekly_return, ma


def indicators(df, ma_n, week_thresh, hold_bars, stop_pct):
    close = df["close"]
    _, weekly_return, ma = _weekly_context(df, ma_n)

    dist_to_ma_pct = (close - ma) / ma * 100.0
    stop_line = close * (1.0 - stop_pct / 100.0)
    close_lag_hold = close.shift(hold_bars)  # shift positivo: solo mira al pasado
    week_thresh_line = pd.Series(-week_thresh / 100.0, index=df.index)

    out = pd.DataFrame(
        {
            "ma": ma,
            "weekly_return": weekly_return,
            "dist_to_ma_pct": dist_to_ma_pct,
            "stop_line": stop_line,
            "close_lag_hold": close_lag_hold,
            "week_thresh_line": week_thresh_line,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, week_thresh, hold_bars, stop_pct):
    close = df["close"]
    thursday_last_mask, weekly_return, ma = _weekly_context(df, ma_n)

    cond_weak = weekly_return < (-week_thresh / 100.0)
    cond_below_ma = close < ma
    candidate = (thursday_last_mask & cond_weak & cond_below_ma).fillna(False).to_numpy()

    close_vals = close.to_numpy()
    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_i = -1

    for i in range(n):
        if in_position:
            stop_price = entry_price * (1.0 - stop_pct / 100.0)
            if close_vals[i] <= stop_price:
                exits[i] = True
                in_position = False
            elif (i - entry_i) >= hold_bars:
                exits[i] = True
                in_position = False

        if (not in_position) and candidate[i] and not exits[i]:
            entries[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_i = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits