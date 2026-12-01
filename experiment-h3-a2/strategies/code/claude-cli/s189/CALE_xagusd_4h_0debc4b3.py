import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_dow": (1, 3, "int"),        # dia de la semana objetivo: 0=lunes ... 3=jueves
    "hour_start": (0, 12, "int"),      # inicio del tramo horario (hora del dia)
    "hour_span": (4, 16, "int"),       # ancho del tramo horario en horas
    "lookback": (6, 40, "int"),        # barras 4h para medir el retorno acumulado previo
    "hold_bars": (2, 12, "int"),       # barras 4h a mantener la posicion
}


def _hour_in_window(hours, start, span):
    end = (start + span) % 24
    if start < end:
        return (hours >= start) & (hours < end)
    else:
        return (hours >= start) | (hours < end)


def indicators(df, entry_dow, hour_start, hour_span, lookback, hold_bars):
    close = df["close"]

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    in_hour_window = _hour_in_window(hour, hour_start, hour_span)
    is_entry_dow = dow == entry_dow

    # retorno acumulado de las ultimas `lookback` barras cerradas (no incluye la barra actual)
    prior_close = close.shift(1)
    lookback_ret = prior_close.pct_change(lookback)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    out["in_hour_window"] = in_hour_window.astype(float)
    out["is_entry_dow"] = is_entry_dow.astype(float)
    out["lookback_ret"] = lookback_ret
    return out


def generate_signals(df, entry_dow, hour_start, hour_span, lookback, hold_bars):
    close = df["close"]
    n = len(df)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    in_hour_window = _hour_in_window(hour, hour_start, hour_span)
    is_entry_dow = dow == entry_dow

    prior_close = close.shift(1)
    lookback_ret = prior_close.pct_change(lookback)
    is_discount = lookback_ret < 0

    # solo la PRIMERA barra cerrada de la semana que cumple dia+hora+condicion de descuento
    candidate = is_entry_dow & in_hour_window & is_discount

    # marca de "misma semana" via (year, week iso) para detectar la primera ocurrencia
    week_id = pd.Series(
        [d.isocalendar()[:2] for d in df.index],
        index=df.index,
    )
    week_id_prev = week_id.shift(1)
    new_week_candidate_block = candidate & ~(
        candidate.shift(1, fill_value=False) & (week_id == week_id_prev)
    )
    entries = candidate & new_week_candidate_block

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if entry_idx == -1:
            if entries_arr[i]:
                entry_idx = i
                entry_price = close_arr[i]
            continue

        bars_since_entry = i - entry_idx
        ret_since_entry = (close_arr[i] / entry_price) - 1.0 if entry_price else 0.0

        if bars_since_entry >= hold_bars or ret_since_entry >= _TAKE_R:
            exits_arr[i] = True
            entry_idx = -1
            entry_price = np.nan
        elif entries_arr[i]:
            # ya hay posicion abierta, ignorar nueva entrada solapada
            pass

    exits = pd.Series(exits_arr, index=df.index)
    entries = entries & ~(entries & exits)  # evita marcar entrada y salida en la misma barra

    return entries, exits


# take_r fijo dentro del contrato de parametros libres (no forma parte de PARAM_SPACE
# porque no debe superar 5 parametros libres); se define como constante de modulo
# ligada a la logica de salida por objetivo de retorno.
_TAKE_R = 0.02