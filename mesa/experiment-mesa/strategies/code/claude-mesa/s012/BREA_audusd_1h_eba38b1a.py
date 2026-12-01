import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_days": (1, 5, "int"),
    "hold_bars": (2, 20, "int"),
}


def _compute_H(df, n_days):
    """H = maximo de los highs de las n_days jornadas de broker COMPLETAS
    inmediatamente anteriores a la jornada en curso. Solo usa dias ya
    cerrados (shift hacia atras sobre la serie diaria), nunca el dia actual."""
    day = pd.Series(df.index.normalize(), index=df.index)
    daily_high = df["high"].groupby(day).max()
    H_daily = daily_high.rolling(window=n_days, min_periods=n_days).max().shift(1)
    H = day.map(H_daily)
    H.index = df.index
    return H.astype(float), day


def indicators(df, n_days, hold_bars):
    n_days = int(round(n_days))
    hold_bars = int(round(hold_bars))

    H, day = _compute_H(df, n_days)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)
    in_window = ((hour >= 13) & (hour <= 19)).astype(float)

    out = pd.DataFrame(
        {
            "H": H,
            "hour": hour,
            "in_window": in_window,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_days, hold_bars):
    n_days = int(round(n_days))
    hold_bars = int(round(hold_bars))

    ind = indicators(df, n_days, hold_bars)
    H_vals = ind["H"].values
    hour_vals = ind["hour"].values.astype(int)
    in_window_vals = ind["in_window"].values.astype(bool)

    close = df["close"]
    prev_close = close.shift(1)
    close_vals = close.values
    prev_close_vals = prev_close.values

    day_series = pd.Series(df.index.normalize(), index=df.index)
    day_vals = day_series.values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position_open = False
    entry_H = np.nan
    bars_held = 0
    pending_exit = False
    entered_day = None

    for i in range(n):
        if position_open:
            bars_held += 1

            if pending_exit:
                # la salida habia caido en la barra de las 00:00:
                # se ejecuta en la primera barra operable siguiente.
                exits[i] = True
                position_open = False
                entry_H = np.nan
                bars_held = 0
                pending_exit = False
                continue

            hit_stop = (not np.isnan(entry_H)) and (close_vals[i] < entry_H)
            hit_time = bars_held >= hold_bars

            if hit_stop or hit_time:
                if hour_vals[i] == 0:
                    pending_exit = True
                else:
                    exits[i] = True
                    position_open = False
                    entry_H = np.nan
                    bars_held = 0
            continue

        # sin posicion abierta: evaluar entrada
        h_i = H_vals[i]
        pc_i = prev_close_vals[i]

        if (
            in_window_vals[i]
            and not np.isnan(h_i)
            and not np.isnan(pc_i)
            and close_vals[i] > h_i
            and pc_i <= h_i
            and (entered_day is None or day_vals[i] != entered_day)
        ):
            entries[i] = True
            position_open = True
            entry_H = h_i
            bars_held = 0
            pending_exit = False
            entered_day = day_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits