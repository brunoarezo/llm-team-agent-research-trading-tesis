import pandas as pd

PARAM_SPACE = {
    "ret_min": (0.0002, 0.0020, "float"),
    "hold_bars": (2, 24, "int"),
    "take": (0.0020, 0.0300, "float"),
}


def indicators(df, ret_min, hold_bars, take):
    idx = df.index
    close = df["close"]

    weekday = pd.Series(idx.weekday, index=idx)

    # Identificador de semana ISO (año*100 + numero de semana), solo para
    # detectar el cambio de semana; no usa nada del futuro.
    iso = idx.isocalendar()
    week_id = iso["year"].astype(int) * 100 + iso["week"].astype(int)
    week_id.index = idx

    # Ultimo cierre conocido del jueves y del viernes, propagado hacia
    # adelante (ffill mira solo hacia atras, nunca hacia el futuro).
    last_thursday_close = close.where(weekday == 3).ffill()
    last_friday_close = close.where(weekday == 4).ffill()

    friday_return = last_friday_close / last_thursday_close - 1.0

    # Primera barra de cada semana en los datos (cambia el week_id respecto
    # a la barra anterior; shift(1) mira hacia atras, es causal).
    is_new_week = week_id.ne(week_id.shift(1))
    is_new_week.iloc[0] = True

    friday_signal = (friday_return <= -ret_min).astype(float)

    out = pd.DataFrame(
        {
            "weekday": weekday.astype(float),
            "week_id": week_id.astype(float),
            "last_thursday_close": last_thursday_close,
            "last_friday_close": last_friday_close,
            "friday_return": friday_return,
            "is_new_week": is_new_week.astype(float),
            "friday_signal": friday_signal,
        },
        index=idx,
    )
    return out


def generate_signals(df, ret_min, hold_bars, take):
    ind = indicators(df, ret_min, hold_bars, take)

    is_new_week = ind["is_new_week"] > 0.5
    friday_signal = ind["friday_signal"] > 0.5

    close = df["close"]
    open_ = df["open"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = 0.0
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            current_ret = close.iloc[i] / entry_price - 1.0
            if bars_since_entry >= hold_bars or abs(current_ret) >= take:
                exits.iloc[i] = True
                in_position = False
            continue

        if bool(is_new_week.iloc[i]) and bool(friday_signal.iloc[i]):
            entries.iloc[i] = True
            in_position = True
            entry_price = float(open_.iloc[i])
            bars_since_entry = 0

    return entries, exits