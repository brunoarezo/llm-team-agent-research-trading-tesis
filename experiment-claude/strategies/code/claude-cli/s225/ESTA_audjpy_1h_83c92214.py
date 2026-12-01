import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 18, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_entrada, hold_bars):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_friday = (dow == 4)

    # Primer open del viernes (dentro de cada semana de viernes), sin usar
    # información futura: se calcula acumulando desde el primer valor de
    # viernes visto en cada bloque contiguo de viernes.
    friday_block_id = (is_friday & ~is_friday.shift(1, fill_value=False)).cumsum()
    friday_block_id = friday_block_id.where(is_friday, np.nan)

    open_series = df["open"]
    # Open de la primera barra de cada bloque de viernes (propagado hacia
    # adelante dentro del bloque, calculado solo con datos ya vistos).
    first_open_friday = open_series.where(
        is_friday & ~is_friday.shift(1, fill_value=False)
    )
    first_open_friday = first_open_friday.ffill().where(is_friday)

    retorno_viernes = df["close"] - first_open_friday

    is_entry_hour = is_friday & (hour == hora_entrada)

    return pd.DataFrame(
        {
            "is_friday": is_friday,
            "hour": hour,
            "first_open_friday": first_open_friday,
            "retorno_viernes": retorno_viernes,
            "is_entry_hour": is_entry_hour,
        },
        index=idx,
    )


def generate_signals(df, hora_entrada, hold_bars):
    ind = indicators(df, hora_entrada, hold_bars)

    entries = (ind["is_entry_hour"]) & (ind["retorno_viernes"] < 0)
    entries = entries.fillna(False)

    n = len(df)
    is_friday = ind["is_friday"].to_numpy()
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in np.where(entries_arr)[0]:
        target = i + hold_bars
        j = i + 1
        last_friday_idx = i
        # Avanza mientras sigamos dentro del viernes y no hayamos llegado
        # al horizonte de salida.
        while j < n and is_friday[j]:
            last_friday_idx = j
            if j >= target:
                break
            j += 1

        if j < n and is_friday[j] and j >= target:
            exit_idx = j
        elif j < n and not is_friday[j]:
            # El viernes terminó antes de agotar hold_bars: salir en la
            # última barra del viernes.
            exit_idx = last_friday_idx
        elif j >= n:
            exit_idx = last_friday_idx
        else:
            exit_idx = min(target, last_friday_idx)

        exits_arr[exit_idx] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits