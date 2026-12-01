import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "d_entry": (0, 4, "int"),
    "hora_corte": (12, 23, "int"),
    "n_lookback": (2, 12, "int"),
    "ret_max": (-0.05, 0.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def _last_bar_before_cutoff_mask(df, d_entry, hora_corte):
    dow = df.index.dayofweek
    hour = df.index.hour
    is_target_day = dow == d_entry
    before_cutoff = hour < hora_corte

    candidate = is_target_day & before_cutoff

    # Determinar, sin usar información futura, si la barra actual es la
    # última candidata del día: solo lo sabemos con certeza al llegar a la
    # última barra de esa condición dentro del día. Para no mirar al futuro,
    # usamos un enfoque basado en el cambio de estado hacia adelante en el
    # tiempo: marcamos la barra donde termina el bloque contiguo "antes del
    # corte" del día objetivo, detectado por transición (barra actual
    # cumple, siguiente NO cumple). Esto requiere conocer la barra
    # siguiente, lo cual es información futura -> en su lugar usamos
    # el cruce de hora: la ultima barra completa antes de hora_corte es
    # aquella cuya hora es la mayor hora < hora_corte que aparece ese día,
    # pero eso también exigiría conocer todas las horas del día por
    # adelantado.
    #
    # Solución sin mirar al futuro: como el timeframe es fijo (4h), las
    # horas de las barras dentro de un día son conocidas de antemano por
    # construcción del grid horario (0,4,8,12,16,20). La "última barra
    # completa antes de hora_corte" es entonces la barra cuya hora es la
    # mayor hora del grid que es estrictamente menor que hora_corte. Esto
    # se calcula fila a fila, usando solo la hora de la propia barra y el
    # parámetro hora_corte (ambos conocidos en el momento de la barra),
    # sin ninguna referencia a barras futuras.
    hours_in_data = np.sort(pd.unique(hour))
    valid_hours = hours_in_data[hours_in_data < hora_corte]
    if len(valid_hours) == 0:
        cutoff_hour = -1
    else:
        cutoff_hour = valid_hours.max()

    is_cutoff_bar = candidate & (hour == cutoff_hour)
    return is_cutoff_bar


def indicators(df, d_entry, hora_corte, n_lookback, ret_max, hold_bars):
    close = df["close"]

    lookback_ret = close.pct_change(periods=n_lookback)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    is_cutoff_bar = _last_bar_before_cutoff_mask(df, d_entry, hora_corte).astype(float)

    out = pd.DataFrame(
        {
            "lookback_ret": lookback_ret,
            "day_of_week": dow.astype(float),
            "hour_of_day": hour.astype(float),
            "is_cutoff_bar": is_cutoff_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, d_entry, hora_corte, n_lookback, ret_max, hold_bars):
    ind = indicators(df, d_entry, hora_corte, n_lookback, ret_max, hold_bars)

    is_cutoff_bar = ind["is_cutoff_bar"] > 0.5
    ret_condition = ind["lookback_ret"] <= ret_max

    entries = (is_cutoff_bar & ret_condition).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    dow = df.index.dayofweek
    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        target_pos = pos + hold_bars

        entry_day = dow[pos]
        max_day = (entry_day + 1) % 7

        limit_pos = pos
        for j in range(pos + 1, n):
            if dow[j] == max_day:
                limit_pos = j
            elif dow[j] not in (entry_day, max_day):
                break
            else:
                limit_pos = j

        last_allowed = pos
        for j in range(pos + 1, n):
            d = dow[j]
            if d == entry_day or d == max_day:
                last_allowed = j
            else:
                break

        exit_pos = min(target_pos, last_allowed)
        if exit_pos > pos and exit_pos < n:
            exits.iloc[exit_pos] = True
        elif exit_pos >= n:
            exits.iloc[n - 1] = True

    return entries, exits