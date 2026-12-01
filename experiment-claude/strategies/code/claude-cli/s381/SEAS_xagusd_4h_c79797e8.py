import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (1, 2, "int"),
    "dia_salida": (3, 4, "int"),
    "n_tendencia": (20, 200, "int"),
    "hold_max": (6, 60, "int"),
    "lookback_debilidad": (1, 5, "int"),
}


def indicators(df, dia_entrada, dia_salida, n_tendencia, hold_max, lookback_debilidad):
    close = df["close"]

    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    close_prev1 = close.shift(1)
    close_prev_lb = close.shift(1 + lookback_debilidad)
    debilidad = close_prev1 - close_prev_lb

    dow = df.index.dayofweek
    dow_series = pd.Series(dow, index=df.index)

    is_first_bar_of_day = dow_series != dow_series.shift(1)
    is_first_bar_of_day.iloc[0] = True

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["debilidad"] = debilidad
    out["close_prev1"] = close_prev1
    out["dow"] = dow_series
    out["is_first_bar_of_day"] = is_first_bar_of_day

    return out


def generate_signals(df, dia_entrada, dia_salida, n_tendencia, hold_max, lookback_debilidad):
    ind = indicators(df, dia_entrada, dia_salida, n_tendencia, hold_max, lookback_debilidad)

    close = df["close"]
    sma_tendencia = ind["sma_tendencia"]
    debilidad = ind["debilidad"]
    close_prev1 = ind["close_prev1"]
    dow = ind["dow"]
    is_first_bar_of_day = ind["is_first_bar_of_day"]

    cond_debilidad = debilidad < 0
    cond_tendencia = close_prev1 > sma_tendencia

    entries_raw = (
        is_first_bar_of_day
        & (dow == dia_entrada)
        & cond_debilidad
        & cond_tendencia
    )
    entries_raw = entries_raw.fillna(False)

    exits_target_raw = (is_first_bar_of_day & (dow == dia_salida)).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entries_arr = entries_raw.to_numpy()
    exits_target_arr = exits_target_raw.to_numpy()

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exits_target_arr[i] or bars_in_position >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_position = 0

    entries_series = pd.Series(entries, index=df.index)
    exits_series = pd.Series(exits, index=df.index)

    return entries_series, exits_series