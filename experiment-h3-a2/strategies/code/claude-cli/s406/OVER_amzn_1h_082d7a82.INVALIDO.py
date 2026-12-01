import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_thr": (-0.02, -0.001, "float"),
    "close_pos": (0.1, 0.5, "float"),
    "hold_bars": (1, 5, "int"),
}

# Horas de barra (hora de apertura de la barra, no de cierre) que identifican
# la primera y la ultima barra de la sesion regular en datos horarios de NYSE
# (sesion 09:30-16:00). Se derivan unicamente del propio timestamp de la
# barra, nunca de barras futuras.
FIRST_BAR_HOUR = 9
LAST_BAR_HOUR = 15


def indicators(df, ret_thr, close_pos, hold_bars):
    day = df.index.normalize()
    hour = df.index.hour

    # Apertura de la sesion: primer valor del dia. Esa barra siempre ocurrio
    # antes (o es) la barra actual, por lo que no introduce informacion futura.
    day_open = df.groupby(day)["open"].transform("first")

    # Maximo/minimo acumulados DENTRO del dia hasta la barra actual (causales):
    # en la ultima barra del dia coinciden con el high/low de toda la sesion,
    # pero se calculan barra a barra usando solo el pasado de ese mismo dia.
    day_cummax_high = df.groupby(day)["high"].cummax()
    day_cummin_low = df.groupby(day)["low"].cummin()

    session_ret = (df["close"] - day_open) / day_open

    rng = day_cummax_high - day_cummin_low
    close_position = (df["close"] - day_cummin_low) / rng.replace(0.0, np.nan)

    is_last_bar = (hour == LAST_BAR_HOUR).astype(float)
    is_first_bar = (hour == FIRST_BAR_HOUR).astype(float)

    out = pd.DataFrame(
        {
            "day_open": day_open,
            "day_cummax_high": day_cummax_high,
            "day_cummin_low": day_cummin_low,
            "session_ret": session_ret,
            "close_position": close_position,
            "is_last_bar": is_last_bar,
            "is_first_bar": is_first_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ret_thr, close_pos, hold_bars):
    ind = indicators(df, ret_thr, close_pos, hold_bars)

    is_last_bar = ind["is_last_bar"] > 0.5
    is_first_bar = ind["is_first_bar"] > 0.5
    session_ret = ind["session_ret"]
    close_pos_val = ind["close_position"]

    # Condicion evaluada sobre la barra YA CERRADA (la ultima de la sesion):
    # retorno de la sesion debil y cierre en la parte baja del rango diario.
    weak_close_signal = (
        is_last_bar
        & (session_ret < ret_thr)
        & (close_pos_val < close_pos)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_first_bar_arr = is_first_bar.to_numpy()
    first_bar_positions = np.flatnonzero(is_first_bar_arr)
    entry_positions = np.flatnonzero(weak_close_signal.to_numpy())

    for pos in entry_positions:
        entries.iloc[pos] = True

        max_pos = min(pos + int(hold_bars), n - 1)

        # Primera barra de una sesion posterior (hour == FIRST_BAR_HOUR) que
        # aparezca despues de la entrada y dentro del limite de hold_bars.
        candidates = first_bar_positions[
            (first_bar_positions > pos) & (first_bar_positions <= max_pos)
        ]

        if len(candidates) > 0:
            exit_pos = candidates[0]
        else:
            # No se materializo la apertura siguiente dentro del limite:
            # se sale como maximo a los hold_bars barras.
            exit_pos = max_pos

        exits.iloc[exit_pos] = True

    return entries, exits