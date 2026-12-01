import pandas as pd
import numpy as np

PARAM_SPACE = {
    "weekday_start": (0, 2, "int"),     # 0=lunes, 1=martes, 2=miercoles (inicio del conjunto de dias)
    "weekday_span": (1, 3, "int"),      # cuantos dias consecutivos desde weekday_start entran en el conjunto
    "weak_thresh": (0.1, 2.0, "float"), # multiplo del ATR diario que define "sesion previa debil"
    "atr_days": (5, 50, "int"),         # ventana del ATR diario
    "hold_bars": (2, 15, "int"),        # barras de 1h maximas en la operacion
}


def _daily_building_blocks(df, atr_days):
    """Agrega barras de 1h a nivel de sesion (dia) y calcula ATR diario,
    sin usar jamas informacion de dias posteriores."""
    day_key = df.index.floor("D")

    daily_open = df["open"].groupby(day_key).transform("first")
    daily_high = df["high"].groupby(day_key).transform("max")
    daily_low = df["low"].groupby(day_key).transform("min")
    daily_close = df["close"].groupby(day_key).transform("last")

    daily = pd.DataFrame({
        "o": daily_open.groupby(day_key).first(),
        "h": daily_high.groupby(day_key).first(),
        "l": daily_low.groupby(day_key).first(),
        "c": daily_close.groupby(day_key).first(),
    })

    prev_close = daily["c"].shift(1)
    tr = pd.concat([
        daily["h"] - daily["l"],
        (daily["h"] - prev_close).abs(),
        (daily["l"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_days, min_periods=atr_days).mean()

    day_change = daily["c"] - daily["o"]
    day_range = (daily["h"] - daily["l"]).replace(0.0, np.nan)
    close_pos = (daily["c"] - daily["l"]) / day_range

    frame = pd.DataFrame({
        "day_change": day_change,
        "day_atr": atr,
        "day_close_pos": close_pos,
        "day_high": daily["h"],
    })
    # desplazamos: para el dia D, dejamos los valores de la sesion previa D-1,
    # que ya esta totalmente cerrada y es por tanto informacion legitima.
    prev_frame = frame.shift(1)

    bar_num = df.groupby(day_key).cumcount()
    is_first_bar = (bar_num == 0)

    return day_key, prev_frame, is_first_bar


def indicators(df, weekday_start, weekday_span, weak_thresh, atr_days, hold_bars):
    day_key, prev_frame, is_first_bar = _daily_building_blocks(df, atr_days)

    prev_change = day_key.map(prev_frame["day_change"])
    prev_atr = day_key.map(prev_frame["day_atr"])
    prev_close_pos = day_key.map(prev_frame["day_close_pos"])
    prev_day_high = day_key.map(prev_frame["day_high"])

    weekday = pd.Series(df.index, index=df.index).dt.weekday

    out = pd.DataFrame({
        "prev_day_change": prev_change.values,
        "prev_day_atr": prev_atr.values,
        "prev_day_close_pos": prev_close_pos.values,
        "prev_day_high": prev_day_high.values,
        "weekday": weekday.values,
        "is_first_bar_of_session": is_first_bar.astype(float).values,
    }, index=df.index)

    return out


def generate_signals(df, weekday_start, weekday_span, weak_thresh, atr_days, hold_bars):
    ind = indicators(df, weekday_start, weekday_span, weak_thresh, atr_days, hold_bars)

    start = int(weekday_start)
    span = int(weekday_span)
    allowed_days = set(range(start, min(start + span, 5)))

    weekday_ok = ind["weekday"].isin(allowed_days)
    first_bar_ok = ind["is_first_bar_of_session"] > 0.5

    weak_ok = ind["prev_day_change"] < (-weak_thresh * ind["prev_day_atr"])
    lower_third_ok = ind["prev_day_close_pos"] <= (1.0 / 3.0)

    raw_signal = (weekday_ok & first_bar_ok & weak_ok & lower_third_ok).fillna(False).to_numpy()
    prev_high_vals = ind["prev_day_high"].to_numpy()
    close_vals = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    target = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            price_target_hit = (not np.isnan(target)) and (close_vals[i] > target)
            time_hit = bars_held >= hold_bars
            if price_target_hit or time_hit:
                exits[i] = True
                in_position = False
                target = np.nan
                bars_held = 0
        else:
            if raw_signal[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                target = prev_high_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits