import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "min_n": (5, 40, "int"),
    "ma_n": (10, 80, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, hora_entrada, min_n, ma_n, hold_bars):
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    # Mínimo de las min_n barras PREVIAS a la actual (excluye la barra actual)
    min_n_i = int(min_n)
    rolling_min_low_prev = low.rolling(window=min_n_i, min_periods=min_n_i).min().shift(1)

    # Media móvil de ma_n barras (incluye la barra actual, solo pasado)
    ma_n_i = int(ma_n)
    ma = close.rolling(window=ma_n_i, min_periods=ma_n_i).mean()

    hour_of_day = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "rolling_min_low_prev": rolling_min_low_prev,
            "ma": ma,
            "hour_of_day": hour_of_day,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, min_n, ma_n, hold_bars):
    ind = indicators(df, hora_entrada, min_n, ma_n, hold_bars)

    low = df["low"].astype(float)
    close = df["close"].astype(float)
    n = len(df)

    hora_entrada_i = int(hora_entrada)
    hold_bars_i = int(hold_bars)

    is_entry_hour = ind["hour_of_day"] == float(hora_entrada_i)
    structure_ok = low > ind["rolling_min_low_prev"]
    trend_ok = close > ind["ma"]

    raw_entry = (is_entry_hour & structure_ok & trend_ok).fillna(False)
    raw_entry = raw_entry.astype(bool)

    # Series nuevas, propiedad exclusiva de esta función: seguras para asignar por posición.
    entries = pd.Series(False, index=df.index, dtype=bool)
    exits = pd.Series(False, index=df.index, dtype=bool)

    raw_entry_list = raw_entry.tolist()
    threshold_list = ind["rolling_min_low_prev"].tolist()
    close_list = close.tolist()

    in_position = False
    bars_held = 0
    threshold = None

    for i in range(n):
        if not in_position:
            if raw_entry_list[i]:
                entries.iat[i] = True
                in_position = True
                bars_held = 0
                threshold = threshold_list[i]
        else:
            bars_held += 1
            close_now = close_list[i]

            broke_structure = False
            if threshold is not None and not (isinstance(threshold, float) and math.isnan(threshold)):
                if close_now < threshold:
                    broke_structure = True

            time_exit = bars_held >= hold_bars_i

            if broke_structure or time_exit:
                exits.iat[i] = True
                in_position = False
                bars_held = 0
                threshold = None

    return entries, exits