import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_semana": (-0.02, 0.02, "float"),
    "hold_bars": (2, 40, "int"),
    "hora_entrada": (0, 23, "int"),
}


def indicators(df, umbral_semana, hold_bars, hora_entrada):
    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... viernes=4, sabado=5, domingo=6
    week_id = idx.isocalendar().year.astype(str) + "-" + idx.isocalendar().week.astype(str)

    # precio de apertura de la semana (primer open de la semana en curso, con barras ya cerradas)
    week_open = df.groupby(week_id)["open"].transform("first")

    # retorno acumulado de la semana en curso hasta el cierre de la barra actual
    week_return = (df["close"] - week_open) / week_open

    # retorno acumulado de la semana medido con barras ya cerradas hasta el jueves:
    # usamos shift(1) para asegurarnos de no incluir la barra en curso en la decisión de esa misma barra
    week_return_closed = week_return.shift(1)

    is_friday = pd.Series(dow == 4, index=idx)
    is_entry_hour = pd.Series(idx.hour == hora_entrada, index=idx)

    out = pd.DataFrame(index=idx)
    out["week_return"] = week_return
    out["week_return_closed"] = week_return_closed
    out["is_friday"] = is_friday.astype(float)
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["dow"] = dow.astype(float)
    return out


def generate_signals(df, umbral_semana, hold_bars, hora_entrada):
    ind = indicators(df, umbral_semana, hold_bars, hora_entrada)
    idx = df.index
    dow = idx.dayofweek

    is_friday = ind["is_friday"] == 1.0
    is_entry_hour = ind["is_entry_hour"] == 1.0
    week_contained = ind["week_return_closed"] < umbral_semana

    entries = is_friday & is_entry_hour & week_contained.fillna(False)

    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=idx)

    # último índice de barra de cada viernes (última barra con dow==4 dentro de ese bloque)
    is_fri_bool = (dow == 4)
    # detectar fin de bloque de viernes: barra actual es viernes y la siguiente no lo es (o es la última barra)
    next_is_fri = np.append(is_fri_bool[1:], False)
    friday_last_bar = is_fri_bool & (~next_is_fri)

    entry_positions = np.flatnonzero(entries.to_numpy())
    friday_last_positions = np.flatnonzero(friday_last_bar)

    for pos in entry_positions:
        target_by_hold = pos + hold_bars
        # próxima última barra de viernes en o después de la entrada
        later_friday_ends = friday_last_positions[friday_last_positions >= pos]
        if len(later_friday_ends) > 0:
            target_by_friday_close = later_friday_ends[0]
            exit_pos = min(target_by_hold, target_by_friday_close)
        else:
            exit_pos = target_by_hold

        if exit_pos >= n:
            exit_pos = n - 1

        exits.iloc[exit_pos] = True

    return entries, exits