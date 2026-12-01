import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_mult": (1.0, 4.0, "float"),
    "ret_floor": (0.01, 0.08, "float"),
    "atr_n": (5, 60, "int"),
}


def _prep(df, atr_n):
    idx = df.index
    day = pd.Series(idx.date, index=idx)

    # última barra de cada día hábil: el día siguiente en la serie es distinto
    next_day = day.shift(-1)
    is_last_bar = (day != next_day)
    # la última barra observada en los datos nunca se sabe si es "última del día"
    # hasta que llega la siguiente barra (de otro día); al no tener barra futura
    # aún, no se puede confirmar -> se marca False para evitar mirar adelante.
    is_last_bar.iloc[-1] = False

    bar_range = df["high"] - df["low"]
    avg_range = bar_range.rolling(atr_n, min_periods=atr_n).mean()

    # cierre de la última barra de cada día hábil, propagado hacia adelante
    # solo con información ya conocida en ese instante (ffill de valores pasados)
    last_close_of_day = df["close"].where(is_last_bar).ffill()
    # retorno de sesión completa: cierre última barra actual vs cierre última
    # barra del día hábil previo (el valor previo de last_close_of_day antes
    # de la actualización de esta misma barra)
    prev_last_close = last_close_of_day.shift(1)
    day_return = (df["close"] - prev_last_close) / prev_last_close

    return day, is_last_bar, bar_range, avg_range, day_return


def indicators(df, range_mult, ret_floor, atr_n):
    day, is_last_bar, bar_range, avg_range, day_return = _prep(df, atr_n)

    out = pd.DataFrame(index=df.index)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = bar_range / avg_range
    out["day_return"] = day_return
    out["range_mult_threshold"] = range_mult
    out["ret_floor_threshold"] = -ret_floor
    return out


def generate_signals(df, range_mult, ret_floor, atr_n):
    day, is_last_bar, bar_range, avg_range, day_return = _prep(df, atr_n)

    range_ratio = bar_range / avg_range
    no_capitulacion = range_ratio < range_mult
    no_derrumbe = day_return > (-ret_floor)

    entries = is_last_bar & no_capitulacion & no_derrumbe & avg_range.notna() & day_return.notna()

    # salida: primera barra de cada día hábil (el día es distinto del día
    # de la barra anterior, usando solo información pasada -> shift(1))
    prev_day = day.shift(1)
    is_first_bar = (day != prev_day)
    is_first_bar.iloc[0] = False  # sin barra previa conocida, no se confirma

    exits = is_first_bar

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits