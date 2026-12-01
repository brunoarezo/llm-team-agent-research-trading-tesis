import pandas as pd
import numpy as np

PARAM_SPACE = {
    "threshold": (0.001, 0.02, "float"),
    "friday_n": (1, 4, "int"),
    "week_n": (10, 40, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, threshold, friday_n, week_n, hold_bars):
    """
    Calcula los componentes continuos necesarios para detectar el patrón:
    - weekday: día de la semana de cada barra (0=lunes ... 6=domingo).
    - is_reopen: 1 en la primera barra tras un hueco de fin de semana
      (la barra anterior fue viernes y la actual ya no lo es).
    - r_viernes: retorno del tramo final del viernes, medido con
      friday_n barras ya cerradas (close de hace 1 barra vs close de
      hace 1+friday_n barras). Solo tiene sentido leerlo en barras
      is_reopen, pero se calcula para toda la serie sin usar datos
      futuros.
    - r_semana: retorno del resto de la semana, medido con week_n
      barras anteriores al tramo del viernes.
    """
    close = df["close"]
    weekday = pd.Series(df.index.dayofweek, index=df.index)

    prev_weekday = weekday.shift(1)
    is_reopen = ((prev_weekday == 4) & (weekday != 4)).astype(int)
    # la primera barra de la serie no tiene prev_weekday definido
    is_reopen.iloc[0] = 0

    # tramo final del viernes: desde close.shift(1+friday_n) hasta close.shift(1)
    close_fin_viernes = close.shift(1)
    close_inicio_tramo = close.shift(1 + friday_n)
    r_viernes = close_fin_viernes / close_inicio_tramo - 1.0

    # resto de la semana: desde close.shift(1+friday_n+week_n) hasta close.shift(1+friday_n)
    close_inicio_semana = close.shift(1 + friday_n + week_n)
    r_semana = close_inicio_tramo / close_inicio_semana - 1.0

    out = pd.DataFrame(
        {
            "weekday": weekday,
            "is_reopen": is_reopen,
            "r_viernes": r_viernes,
            "r_semana": r_semana,
        },
        index=df.index,
    )
    return out


def generate_signals(df, threshold, friday_n, week_n, hold_bars):
    """
    Entra en la primera barra tras el hueco de fin de semana cuando el
    tramo final del viernes vendió (r_viernes < -threshold) mientras el
    resto de la semana no había caído (r_semana >= 0): firma de
    aplanamiento de inventario contra la dirección semanal, no de
    información nueva.

    Sale automáticamente hold_bars barras después de cada entrada, sin
    condición de precio.
    """
    ind = indicators(df, threshold, friday_n, week_n, hold_bars)

    is_reopen = ind["is_reopen"] == 1
    r_viernes = ind["r_viernes"]
    r_semana = ind["r_semana"]

    condicion_venta_viernes = r_viernes < -threshold
    condicion_semana_no_bajista = r_semana >= 0.0

    entries = is_reopen & condicion_venta_viernes & condicion_semana_no_bajista
    entries = entries.fillna(False).astype(bool)

    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits