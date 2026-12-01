import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sd": (10, 60, "int"),
    "k_sd": (0.5, 3.0, "float"),
    "hold_bars": (4, 20, "int"),
}


def indicators(df, n_sd, k_sd, hold_bars):
    # k_sd y hold_bars no intervienen en el cálculo de los indicadores
    # continuos (afectan al umbral de entrada y a la salida respectivamente,
    # en generate_signals), pero se declaran para respetar el contrato.
    _ = (k_sd, hold_bars)

    idx = df.index
    hour = idx.hour
    minute = idx.minute
    day = pd.Series(idx.normalize(), index=idx)

    asian_open_mask = (hour == 0) & (minute == 0)
    asian_close_mask = (hour == 5) & (minute == 30)

    open_at_open = df["open"].where(asian_open_mask)
    close_at_close = df["close"].where(asian_close_mask)

    # Propaga hacia delante SOLO dentro del mismo día: antes de que ocurra
    # la barra de apertura/cierre asiático el valor es NaN (no hay fuga de
    # información futura).
    asian_open_price = open_at_open.groupby(day).ffill()
    asian_close_price = close_at_close.groupby(day).ffill()

    asian_return = asian_close_price / asian_open_price - 1.0

    # Retorno de sesión, uno por día (disponible desde el cierre asiático).
    daily_return = asian_return.groupby(day).last()
    # Desviación típica sobre las n_sd sesiones previas, excluyendo la
    # sesión del propio día (shift(1)) para no usar información del día
    # actual en su propio umbral.
    daily_std = daily_return.rolling(n_sd, min_periods=n_sd).std()
    daily_std_prev = daily_std.shift(1)

    roll_std = day.map(daily_std_prev)

    # Extensión del movimiento desde el cierre asiático (NaN hasta que la
    # sesión asiática está cerrada y materializada).
    extension_return = df["close"] / asian_close_price - 1.0
    zscore = extension_return / roll_std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "asian_open_price": asian_open_price,
            "asian_close_price": asian_close_price,
            "asian_return": asian_return,
            "roll_std": roll_std,
            "extension_return": extension_return,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df, n_sd, k_sd, hold_bars):
    ind = indicators(df, n_sd, k_sd, hold_bars)

    idx = df.index
    hour = idx.hour
    minute = idx.minute
    day = pd.Series(idx.normalize(), index=idx)

    # Ventana de arranque europeo: barras 07:00, 07:30, 08:00, 08:30
    # (cubren hasta las 09:00 UTC).
    window_mask = (hour == 7) | (hour == 8)

    zscore = ind["zscore"]
    valid = zscore.notna()  # exige sesión asiática cerrada y std materializada

    # Extensión bajista más allá de k_sd desviaciones -> posible entrada larga
    # (se apuesta a la reversión, no a la continuación).
    raw_condition = window_mask & valid & (zscore <= -k_sd)

    # Solo la primera barra del día que cumple la condición dispara señal.
    cum_in_day = raw_condition.groupby(day).cumsum()
    first_signal = raw_condition & (cum_in_day == 1)

    # La entrada se marca en la apertura de la barra SIGUIENTE a la que
    # confirma la condición.
    entry_trigger = first_signal.shift(1).fillna(False)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    n = len(df)
    hour_arr = hour.values
    minute_arr = minute.values
    day_vals = day.values
    hold_bars = int(hold_bars)

    entry_positions = np.where(entry_trigger.values)[0]
    last_exit_pos = -1

    for pos in entry_positions:
        if pos <= last_exit_pos:
            # ya hay una posición abierta de una entrada previa: se ignora
            continue

        entries.iloc[pos] = True
        current_day = day_vals[pos]
        limit = min(n - 1, pos + hold_bars)

        exit_pos = limit
        for j in range(pos, limit + 1):
            if day_vals[j] != current_day:
                # cambio de día antes de cumplir cualquier condición de
                # salida: se cierra en la última barra del día de entrada
                exit_pos = max(pos, j - 1)
                break
            if hour_arr[j] == 14 and minute_arr[j] == 30:
                # barra que cierra a las 15:00 UTC
                exit_pos = j
                break
            if j == limit:
                exit_pos = j

        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits