import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "ancho_franja": (1, 6, "int"),
    "hold_bars": (4, 60, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_period": (10, 100, "int"),
}


def indicators(df, hora_entrada, ancho_franja, hold_bars, stop_atr, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    day_key = pd.Series(idx.date, index=idx)

    # apertura del día en curso: fijada por la primera barra del propio día
    # (dato causal, disponible desde que empieza la sesión)
    open_of_day = open_.groupby(day_key).transform("first")
    ret_from_open = close / open_of_day - 1.0

    is_friday = (dow == 4)
    franja_hours = [(hora_entrada + i) % 24 for i in range(ancho_franja)]
    in_franja = hour.isin(franja_hours)

    # ATR causal: true range con cierre previo, media trailing
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=idx)
    out["ret_from_open"] = ret_from_open
    out["is_friday"] = is_friday.astype(float)
    out["in_franja"] = in_franja.astype(float)
    out["atr"] = atr
    out["hour"] = hour.astype(float)
    return out


def generate_signals(df, hora_entrada, ancho_franja, hold_bars, stop_atr, atr_period):
    ind = indicators(df, hora_entrada, ancho_franja, hold_bars, stop_atr, atr_period)
    close = df["close"]
    low = df["low"]

    friday_red = (ind["is_friday"] > 0.5) & (ind["ret_from_open"] < 0.0)
    candidate_entry = friday_red & (ind["in_franja"] > 0.5) & ind["atr"].notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = ind["atr"].to_numpy()
    cand_vals = candidate_entry.to_numpy()

    in_position = False
    stop_level = -np.inf
    exit_target_i = -1

    for i in range(n):
        exited_this_bar = False
        if in_position:
            hit_stop = close_vals[i] < stop_level
            hit_time = i >= exit_target_i
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                exited_this_bar = True

        if (not in_position) and (not exited_this_bar) and cand_vals[i]:
            entries[i] = True
            in_position = True
            stop_level = low_vals[i] - stop_atr * atr_vals[i]
            exit_target_i = i + hold_bars

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits