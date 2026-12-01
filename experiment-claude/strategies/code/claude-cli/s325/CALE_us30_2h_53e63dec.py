import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "umbral_debilidad": (-0.03, 0.03, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, dia_entrada, umbral_debilidad, hold_bars):
    idx = df.index

    # Fecha (día calendario) de cada barra y día de la semana de esa barra.
    date = pd.Series(idx.date, index=idx)
    weekday = pd.Series(idx.dayofweek, index=idx)

    # Primera barra de cada día: se detecta comparando con la barra anterior
    # (shift(1) hacia atrás, nunca hacia adelante) -> no usa información futura.
    is_new_day = (date != date.shift(1)).fillna(True)

    # Agregados diarios (open/close) construidos solo con las barras del propio
    # día. No se usan directamente sobre la barra corriente: se desplazan un
    # día HACIA ADELANTE en el tiempo (shift(1) = día anterior), de modo que
    # en cualquier barra del día D solo se conoce el retorno del día D-1, que
    # ya está totalmente cerrado.
    daily = df.resample("1D").agg(o=("open", "first"), c=("close", "last")).dropna()
    daily_ret = daily["c"] / daily["o"] - 1.0
    daily_weekday = pd.Series(pd.DatetimeIndex(daily.index).dayofweek, index=daily.index)

    daily_ret.index = pd.DatetimeIndex(daily.index).date
    daily_weekday.index = pd.DatetimeIndex(daily.index).date

    prev_day_ret_by_date = daily_ret.shift(1)  # retorno del día de trading anterior
    prev_day_wd_by_date = daily_weekday.shift(1)  # día de la semana del día anterior

    prev_day_return = date.map(prev_day_ret_by_date)
    prev_day_weekday = date.map(prev_day_wd_by_date)

    is_friday = weekday == 4

    out = pd.DataFrame(index=idx)
    out["weekday"] = weekday
    out["is_new_day"] = is_new_day.astype(float)
    out["prev_day_return"] = prev_day_return
    out["prev_day_weekday"] = prev_day_weekday
    out["is_friday"] = is_friday.astype(float)
    return out


def generate_signals(df, dia_entrada, umbral_debilidad, hold_bars):
    ind = indicators(df, dia_entrada, umbral_debilidad, hold_bars)

    is_new_day = ind["is_new_day"].astype(bool)
    prev_day_return = ind["prev_day_return"]
    prev_day_weekday = ind["prev_day_weekday"]
    is_friday = ind["is_friday"].astype(bool)

    # Entrada: primera barra del día siguiente a un día completo cuyo día de
    # la semana fue `dia_entrada` y cuyo retorno cerrado (close/open - 1) fue
    # inferior a `umbral_debilidad`. Todo lo usado (día anterior, ya cerrado)
    # está disponible en el momento de esa primera barra: no hay look-ahead.
    entries = (
        is_new_day
        & (prev_day_weekday == dia_entrada)
        & (prev_day_return < umbral_debilidad)
    )
    entries = entries.fillna(False)

    # Salida por tiempo: `hold_bars` barras después de la entrada. shift(n)
    # con n positivo mira hacia atrás en el tiempo (en la barra t se pregunta
    # si hubo una entrada en t - hold_bars), por lo que no usa información
    # futura.
    exit_by_hold = entries.shift(hold_bars, fill_value=False)

    # Salida forzada antes del fin de semana: cualquier barra de viernes es
    # candidata a cerrar la posición si sigue abierta (el motor de backtest
    # solo cierra si hay posición abierta; en caso contrario la señal no
    # tiene efecto). Se basa únicamente en el día de la semana de la propia
    # barra, dato disponible en el instante en que la barra cierra.
    exits = (exit_by_hold | is_friday).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits