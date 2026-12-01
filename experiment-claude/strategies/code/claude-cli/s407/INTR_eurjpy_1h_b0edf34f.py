import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_inicio": (0, 4, "int"),
    "pos_umbral": (0.1, 0.5, "float"),
    "pos_salida": (0.5, 0.9, "float"),
    "hold_bars": (2, 30, "int"),
}


def indicators(df, dia_inicio, pos_umbral, pos_salida, hold_bars):
    close = df["close"]
    dow = df.index.dayofweek

    week_id = df.index.to_period("W-SUN").astype(str)
    week_group = pd.Series(week_id, index=df.index)

    # min/max usando solo barras ya cerradas de la semana en curso
    # (shift(1) para excluir la barra actual, cummin/cummax dentro del grupo semanal)
    prev_close = close.shift(1)
    grouped = prev_close.groupby(week_group)
    week_min = grouped.cummin()
    week_max = grouped.cummax()

    rango = week_max - week_min
    pos_semana = (close - week_min) / rango.replace(0, np.nan)

    ret_prev = close.pct_change(1).shift(1)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["week_min"] = week_min
    out["week_max"] = week_max
    out["pos_semana"] = pos_semana
    out["ret_prev"] = ret_prev
    return out


def generate_signals(df, dia_inicio, pos_umbral, pos_salida, hold_bars):
    ind = indicators(df, dia_inicio, pos_umbral, pos_salida, hold_bars)

    dow = ind["dow"]
    pos_semana = ind["pos_semana"]
    ret_prev = ind["ret_prev"]

    dias_validos = dow >= dia_inicio
    dias_validos &= dow <= 4

    entry_cond = (
        dias_validos
        & (pos_semana < pos_umbral)
        & (ret_prev < 0)
        & pos_semana.notna()
        & ret_prev.notna()
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    pos_semana_arr = pos_semana.to_numpy()
    entry_cond_arr = entry_cond.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            salida_por_tiempo = bars_held >= hold_bars
            salida_por_pos = (
                not np.isnan(pos_semana_arr[i]) and pos_semana_arr[i] > pos_salida
            )
            if salida_por_tiempo or salida_por_pos:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_cond_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits