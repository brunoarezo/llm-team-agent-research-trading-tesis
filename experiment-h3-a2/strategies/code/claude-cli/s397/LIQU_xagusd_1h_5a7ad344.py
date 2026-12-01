import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "max_viernes_ret": (-0.015, 0.003, "float"),
    "hold_bars": (1, 10, "int"),
    "hold_max": (8, 60, "int"),
}


def _daily_friday_return(df):
    """
    Construye, para cada barra, el retorno de cierre-a-cierre de la sesion
    completa del viernes INMEDIATAMENTE ANTERIOR, junto con el indicador de
    que la barra actual es la primera barra tras un salto de fin de semana
    (viernes -> lunes). Todo se calcula agregando por dia calendario y luego
    desplazando una posicion hacia adelante en el eje de dias, de modo que
    el resumen de un dia solo se conoce y se usa en dias POSTERIORES, nunca
    dentro del mismo dia que lo genera.
    """
    date = pd.Series(df.index.normalize(), index=df.index)

    # Resumen por dia natural: apertura del primer bar y cierre del ultimo.
    daily_open = df["open"].groupby(date).first()
    daily_close = df["close"].groupby(date).last()
    daily_ret = daily_close / daily_open - 1.0

    daily_index = daily_open.index  # dias unicos, ordenados
    dow = pd.Series(daily_index.dayofweek, index=daily_index)
    gap_days = pd.Series(daily_index, index=daily_index).diff().dt.days

    prev_dow = dow.shift(1)
    prev_ret = daily_ret.shift(1)

    # Es la primera barra que sigue a un viernes completado, con salto > 1
    # dia natural (confirma que hubo fin de semana de por medio, sin usar
    # ninguna barra futura: todo proviene de dias ya cerrados).
    monday_after_friday_gap = (prev_dow == 4) & (gap_days > 1)

    daily_friday_ret = prev_ret.where(monday_after_friday_gap)

    # Mapear los resumenes diarios (ya desplazados al dia siguiente) sobre
    # cada barra intradia por fecha.
    friday_ret_per_bar = date.map(daily_friday_ret)
    is_monday_gap_per_bar = date.map(monday_after_friday_gap).fillna(False).astype(bool)

    # Primera barra de cada dia natural (se determina con shift(1), solo pasado).
    is_first_bar_of_day = (date != date.shift(1)).fillna(True)

    return friday_ret_per_bar, is_monday_gap_per_bar, is_first_bar_of_day


def indicators(df, max_viernes_ret, hold_bars, hold_max):
    friday_ret, is_monday_gap, is_first_bar = _daily_friday_return(df)

    entry_bar = is_first_bar & is_monday_gap

    out = pd.DataFrame(index=df.index)
    out["friday_session_ret"] = friday_ret
    out["is_monday_gap_bar"] = is_monday_gap.astype(float)
    out["is_first_bar_of_day"] = is_first_bar.astype(float)
    out["entry_bar_flag"] = entry_bar.astype(float)
    out["weak_friday_flag"] = (friday_ret <= max_viernes_ret).astype(float)
    return out


def generate_signals(df, max_viernes_ret, hold_bars, hold_max):
    friday_ret, is_monday_gap, is_first_bar = _daily_friday_return(df)

    entry_bar = is_first_bar & is_monday_gap
    weak_friday = friday_ret <= max_viernes_ret

    entries = (entry_bar & weak_friday).fillna(False).astype(bool)

    hold_bars = int(max(1, hold_bars))
    hold_max = int(max(hold_bars, hold_max))

    exit_normal = entries.shift(hold_bars, fill_value=False)
    exit_forced = entries.shift(hold_max, fill_value=False)

    exits = (exit_normal | exit_forced).astype(bool)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits