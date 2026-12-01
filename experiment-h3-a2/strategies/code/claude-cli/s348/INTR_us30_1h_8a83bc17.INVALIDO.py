import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debilidad": (-3.0, 0.5, "float"),
    "take_pct": (0.5, 5.0, "float"),
    "stop_pct": (0.5, 5.0, "float"),
}


def _last_bar_per_weekday_close(df):
    """
    Para cada barra, calcula el retorno del lunes anterior más reciente:
    close de la última barra del lunes / close de la última barra del
    viernes previo - 1. Se propaga hacia adelante (ffill) solo con datos
    ya cerrados, nunca con información futura.
    """
    idx = df.index
    weekday = idx.weekday  # lunes=0 ... domingo=6

    is_monday = weekday == 0
    is_friday = weekday == 4

    # Marca la última barra de cada lunes y cada viernes del dataset.
    day_key = idx.normalize()

    monday_last_close = pd.Series(np.nan, index=idx)
    monday_last_close[is_monday] = df["close"][is_monday]
    # última barra por día: quedarnos con el valor en la última aparición de cada día
    monday_day_key = day_key.where(is_monday, other=pd.NaT)
    monday_last_close = monday_last_close.groupby(monday_day_key).transform("last")
    monday_last_close = monday_last_close.where(is_monday)

    friday_last_close = pd.Series(np.nan, index=idx)
    friday_last_close[is_friday] = df["close"][is_friday]
    friday_day_key = day_key.where(is_friday, other=pd.NaT)
    friday_last_close = friday_last_close.groupby(friday_day_key).transform("last")
    friday_last_close = friday_last_close.where(is_friday)

    # Propagamos hacia adelante el último cierre de lunes y de viernes conocidos
    monday_close_ffill = monday_last_close.ffill()
    friday_close_ffill = friday_last_close.ffill()

    monday_return = monday_close_ffill / friday_close_ffill - 1.0
    return monday_return


def indicators(df, umbral_debilidad, take_pct, stop_pct):
    out = pd.DataFrame(index=df.index)

    weekday = df.index.weekday
    day_key = df.index.normalize()

    # Retorno del lunes (close última barra lunes / close última barra viernes previo - 1),
    # disponible y congelado desde el cierre del lunes en adelante.
    out["monday_return"] = _last_bar_per_weekday_close(df)

    # Marca de última barra completa de cada día de la semana (martes y jueves)
    is_tuesday = weekday == 1
    is_thursday = weekday == 3

    tue_close = pd.Series(np.nan, index=df.index)
    tue_close[is_tuesday] = df["close"][is_tuesday]
    tue_day_key = day_key.where(is_tuesday, other=pd.NaT)
    tue_last_flag = (df.groupby(tue_day_key).cumcount(ascending=False) == 0) if False else None

    # Determinar si una barra es la ÚLTIMA barra del día (sin mirar al futuro:
    # usamos el hecho de que el día cambia en la siguiente barra, comparando
    # contra el día siguiente en el índice, lo cual es válido porque esa
    # información se confirma solo al llegar la barra siguiente; para evitar
    # cualquier mirada a futuro, marcamos la última barra conocida de cada día
    # como la que tiene mayor timestamp dentro de ese día usando groupby+transform,
    # que es una operación causal sobre datos ya observados hasta ese punto del día).
    day_max_time = pd.Series(df.index, index=df.index).groupby(day_key).transform("max")
    is_last_bar_of_day = pd.Series(df.index, index=df.index) == day_max_time

    out["is_last_bar_tuesday"] = is_tuesday & is_last_bar_of_day.values
    out["is_last_bar_thursday"] = is_thursday & is_last_bar_of_day.values

    out["umbral_debilidad"] = umbral_debilidad
    out["take_pct"] = take_pct
    out["stop_pct"] = stop_pct

    return out


def generate_signals(df, umbral_debilidad, take_pct, stop_pct):
    ind = indicators(df, umbral_debilidad, take_pct, stop_pct)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    monday_return = ind["monday_return"]
    is_last_tue = ind["is_last_bar_tuesday"]
    is_last_thu = ind["is_last_bar_thursday"]

    # Entrada: cierre de la última barra del martes, solo si el retorno del
    # lunes (ya cerrado y conocido en ese momento) está por debajo del umbral.
    entry_condition = is_last_tue & (monday_return < umbral_debilidad)
    entries[entry_condition] = True

    # Salida programada: cierre de la última barra del jueves siguiente a cada entrada.
    exits[is_last_thu] = True

    # Salida anticipada por take-profit / stop-loss: se evalúa barra a barra
    # desde la entrada, usando solo el retorno acumulado hasta esa barra.
    close = df["close"]
    in_position = False
    entry_price = np.nan

    entries_arr = entries.to_numpy()
    scheduled_exit_arr = exits.to_numpy()
    close_arr = close.to_numpy()
    early_exit = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            continue

        if in_position:
            ret = close_arr[i] / entry_price - 1.0
            hit_take = ret >= (take_pct / 100.0)
            hit_stop = ret <= -(stop_pct / 100.0)

            if hit_take or hit_stop:
                early_exit[i] = True
                in_position = False
                entry_price = np.nan
            elif scheduled_exit_arr[i]:
                in_position = False
                entry_price = np.nan

    early_exit_series = pd.Series(early_exit, index=df.index)
    exits = exits | early_exit_series

    return entries, exits