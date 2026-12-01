import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "umbral_debilidad": (-1.5, 0.5, "float"),
    "hold_bars": (1, 12, "int"),
}


def _prev_day_return(df):
    """Retorno del día hábil anterior, calculado solo con barras cerradas
    (close de la última barra de ese día / open de su primera barra - 1),
    y disponible desde la primera barra del día siguiente."""
    day = pd.Series(df.index.date, index=df.index)
    day_open = df["open"].groupby(day).transform("first")
    day_close = df["close"].groupby(day).transform("last")
    day_ret = day_close / day_open - 1.0

    # Serie diaria única en orden cronológico, para poder desplazarla un día.
    unique_days = day.drop_duplicates()
    day_ret_by_day = day_ret.groupby(day).first()
    day_ret_by_day = day_ret_by_day.reindex(unique_days.values)
    prev_ret_by_day = day_ret_by_day.shift(1)  # dato del día anterior, ya cerrado

    prev_ret = day.map(prev_ret_by_day)
    prev_ret.index = df.index
    return prev_ret


def indicators(df, dia_entrada, umbral_debilidad, hold_bars):
    out = pd.DataFrame(index=df.index)
    day = pd.Series(df.index.date, index=df.index)
    out["dow"] = df.index.dayofweek
    out["is_first_bar_of_day"] = (day != day.shift(1)).values
    out["prev_day_return"] = _prev_day_return(df).values
    out["bar_in_day"] = df.groupby(day).cumcount() if False else df.groupby(day.values).cumcount()
    return out


def generate_signals(df, dia_entrada, umbral_debilidad, hold_bars):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    day = pd.Series(df.index.date, index=df.index)
    is_first_bar_of_day = (day != day.shift(1)).values
    dow = df.index.dayofweek.values
    prev_day_return = _prev_day_return(df).values
    bar_in_day = df.groupby(day.values).cumcount().values

    entry_condition = (
        is_first_bar_of_day
        & (dow == dia_entrada)
        & ~np.isnan(prev_day_return)
        & (prev_day_return <= umbral_debilidad / 100.0)
    )

    day_values = day.values
    for i in range(n):
        if not entry_condition[i]:
            continue
        entries.iloc[i] = True

        cur_day = day_values[i]
        exit_idx = i + hold_bars
        # limitar a la última barra del mismo día
        j = i
        last_same_day = i
        while j < n and day_values[j] == cur_day:
            last_same_day = j
            j += 1

        exit_idx = min(exit_idx, last_same_day)
        exits.iloc[exit_idx] = True

    return entries, exits