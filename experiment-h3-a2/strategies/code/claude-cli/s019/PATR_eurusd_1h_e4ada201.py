import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (4, 12, "int"),
    "hora_salida": (13, 21, "int"),
    "hold_bars": (3, 18, "int"),
}


def indicators(df, hora_entrada, hora_salida, hold_bars):
    idx = df.index
    day = idx.normalize()

    # Retorno del día anterior COMPLETO y cerrado (close-to-close diario),
    # calculado sobre días previos al día de cada barra: no hay fuga de futuro.
    daily_close = df["close"].resample("D").last()
    daily_ret = daily_close.pct_change()
    prev_day_ret_by_day = daily_ret.shift(1)  # valor en día D = retorno del día D-1
    prev_day_return = pd.Series(day.map(prev_day_ret_by_day), index=idx)

    hour = pd.Series(idx.hour, index=idx)
    weekday = pd.Series(idx.dayofweek, index=idx)  # lunes=0 ... domingo=6

    out = pd.DataFrame(
        {
            "prev_day_return": prev_day_return,
            "hour": hour.astype(float),
            "weekday": weekday.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, hold_bars):
    ind = indicators(df, hora_entrada, hora_salida, hold_bars)

    idx = df.index
    day = idx.normalize()
    day_series = pd.Series(day, index=idx)
    hour = ind["hour"]
    weekday = ind["weekday"]
    prev_day_return = ind["prev_day_return"]

    # Solo martes (1) y jueves (3): días de provisión de liquidez.
    is_target_day = weekday.isin([1, 3])

    # Primera barra del día cuya hora es >= hora_entrada, en día objetivo.
    entry_time_cond = (hour >= hora_entrada) & is_target_day
    first_entry_time = entry_time_cond & (entry_time_cond.groupby(day_series).cumsum() == 1)

    # Filtro de provisión de liquidez: el día previo cerrado fue negativo.
    entries = (first_entry_time & (prev_day_return < 0)).fillna(False)

    # Primera barra del día cuya hora es >= hora_salida (candidato de salida por horario).
    exit_time_cond = hour >= hora_salida
    first_exit_time = exit_time_cond & (exit_time_cond.groupby(day_series).cumsum() == 1)

    n = len(df)
    positions = np.arange(n)
    pos_series = pd.Series(positions, index=idx)

    # Mapa día -> posición de la barra de salida por horario (si existe ese día).
    exit_pos_by_day = pos_series[first_exit_time].groupby(day_series[first_exit_time]).first()

    exits = pd.Series(False, index=idx)
    entry_positions = positions[entries.values]

    for p in entry_positions:
        d = day[p]
        cand_time = exit_pos_by_day.get(d, np.nan)
        cand_hold = p + hold_bars

        candidates = [cand_hold]
        if not np.isnan(cand_time) and cand_time > p:
            candidates.append(int(cand_time))

        target = min(candidates)
        target = min(target, n - 1)
        exits.iloc[target] = True

    return entries, exits