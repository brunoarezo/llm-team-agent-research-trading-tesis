import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (13, 17, "int"),
    "hora_inicio_tramo": (7, 11, "int"),
    "hold_bars": (2, 8, "int"),
}


def _prev_leg_return(df, hora_inicio_tramo, hora_entrada):
    # Retorno del tramo previo del mismo día de sesión: desde el cierre de la
    # barra de hora_inicio_tramo-1 (apertura del tramo europeo) hasta el
    # cierre de la barra inmediatamente anterior a hora_entrada.
    # Todo construido únicamente con barras ya cerradas.
    hours = df.index.hour
    dates = df.index.normalize()

    close = df["close"]

    # Precio de referencia de inicio de tramo: cierre de la barra anterior a
    # hora_inicio_tramo (aproxima la apertura de la sesión europea), tomado
    # de forma causal buscando dentro del mismo día.
    ref_close = pd.Series(np.nan, index=df.index)
    entry_ref_close = pd.Series(np.nan, index=df.index)

    df_hour = pd.Series(hours, index=df.index)

    # Mapeo por día: cierre en la hora (hora_inicio_tramo - 1) y cierre en la
    # hora (hora_entrada - 1), ambas horas ya cerradas antes de hora_entrada.
    start_mask = df_hour == (hora_inicio_tramo - 1) % 24
    pre_entry_mask = df_hour == (hora_entrada - 1) % 24

    start_series = close.where(start_mask)
    pre_entry_series = close.where(pre_entry_mask)

    start_by_day = start_series.groupby(dates).transform(
        lambda s: s.ffill()
    )
    pre_entry_by_day = pre_entry_series.groupby(dates).transform(
        lambda s: s.ffill()
    )

    leg_return = (pre_entry_by_day - start_by_day) / start_by_day
    return leg_return


def indicators(df, hora_entrada, hora_inicio_tramo, hold_bars):
    hours = df.index.hour
    weekday = df.index.weekday  # 0=lunes ... 1=martes, 2=miércoles

    leg_return = _prev_leg_return(df, hora_inicio_tramo, hora_entrada)

    is_entry_hour = pd.Series(hours == hora_entrada, index=df.index)
    is_target_weekday = pd.Series(np.isin(weekday, [1, 2]), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["leg_return"] = leg_return
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["is_target_weekday"] = is_target_weekday.astype(float)
    out["leg_negative"] = (leg_return < 0).astype(float)

    return out


def generate_signals(df, hora_entrada, hora_inicio_tramo, hold_bars):
    ind = indicators(df, hora_entrada, hora_inicio_tramo, hold_bars)

    leg_return = ind["leg_return"]

    entries = (
        (ind["is_entry_hour"] > 0.5)
        & (ind["is_target_weekday"] > 0.5)
        & (leg_return < 0)
        & leg_return.notna()
    )
    entries = entries.fillna(False)

    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exit_positions = exit_positions[valid]

    exits_arr = np.zeros(n, dtype=bool)
    exits_arr[exit_positions] = True
    exits = pd.Series(exits_arr, index=df.index)

    # Si la salida programada cae fuera de rango, se descarta la entrada
    # correspondiente para no dejar posiciones abiertas sin cierre.
    if valid.sum() < len(entry_positions):
        entries_arr = np.zeros(n, dtype=bool)
        entries_arr[entry_positions[valid]] = True
        entries = pd.Series(entries_arr, index=df.index)

    return entries, exits