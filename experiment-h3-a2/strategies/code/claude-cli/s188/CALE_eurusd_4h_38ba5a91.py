import pandas as pd

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),          # 0=lunes ... 4=viernes
    "usar_signo_previo": (0, 1, "int"),    # 1 = exigir retorno negativo del día previo
    "hold_bars": (2, 12, "int"),           # barras de 4h que dura la posición
}


def indicators(df, dia_entrada, usar_signo_previo, hold_bars):
    date_key = pd.Series(df.index.normalize(), index=df.index)

    is_first_bar_of_day = (date_key != date_key.shift(1)).fillna(True).astype(float)

    weekday = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    grp = df.groupby(date_key)
    day_open = grp["open"].first()
    day_close = grp["close"].last()
    day_return = day_close / day_open - 1.0
    prev_day_return_daily = day_return.shift(1)

    prev_day_return = date_key.map(prev_day_return_daily)

    out = pd.DataFrame(
        {
            "is_first_bar_of_day": is_first_bar_of_day,
            "weekday": weekday,
            "prev_day_return": prev_day_return,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, usar_signo_previo, hold_bars):
    ind = indicators(df, dia_entrada, usar_signo_previo, hold_bars)

    is_first_bar = ind["is_first_bar_of_day"] > 0.5
    day_match = ind["weekday"] == dia_entrada

    if usar_signo_previo == 1:
        signo_ok = ind["prev_day_return"] < 0
    else:
        signo_ok = pd.Series(True, index=df.index)

    entries = (is_first_bar & day_match & signo_ok).fillna(False).astype(bool)

    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits