import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d": (2, 10, "int"),        # ventana en dias naturales antes del fin de mes + primera sesion del mes nuevo
    "r": (0.5, 5.0, "float"),   # umbral de caida mensual (%) que dispara el flujo de rebalanceo comprador
    "h": (2, 40, "int"),        # numero maximo de barras (horas) en la posicion
}


def indicators(df, d, r, h):
    idx = df.index
    month_period = idx.to_period("M")

    # dia natural (sin hora) de cada barra, para identificar sesiones
    day_only = pd.Series(idx.normalize(), index=idx)

    # retorno del mes en curso, medido desde la apertura del primer dato disponible del mes (causal)
    month_open = df.groupby(month_period)["open"].transform("first")
    cur_month_return = df["close"] / month_open - 1.0

    # primer dia de negociacion observado en cada mes -> flag de "primera sesion del mes nuevo"
    first_day_of_month = day_only.groupby(month_period).transform("min")
    is_first_session = (day_only == first_day_of_month).astype(int)

    # distancia en dias naturales al cierre del mes (dato de calendario, conocido de antemano, sin fuga)
    month_end_date = pd.Series(month_period.to_timestamp(how="end"), index=idx).dt.normalize()
    days_to_end = (month_end_date - day_only).dt.days

    # ventana operativa: ultimos d dias naturales del mes o la primera sesion del mes siguiente
    in_window = ((days_to_end <= d) | (is_first_session == 1)).astype(int)

    # retorno mensual "de referencia": en la primera sesion del mes nuevo se usa el retorno YA CERRADO
    # del mes anterior (unico dato disponible en ese momento que explica el flujo de rebalanceo);
    # en el resto de la ventana se usa el retorno acumulado del mes en curso hasta la barra actual.
    month_final_return = cur_month_return.groupby(month_period).transform("last")
    month_final_by_period = cur_month_return.groupby(month_period).last()
    prev_month_final_by_period = month_final_by_period.shift(1)
    period_series = pd.Series(month_period, index=idx)
    prev_month_return = period_series.map(prev_month_final_by_period)

    reference_return = np.where(is_first_session == 1, prev_month_return.values, cur_month_return.values)
    reference_return = pd.Series(reference_return, index=idx)

    out = pd.DataFrame(index=idx)
    out["cur_month_return"] = cur_month_return
    out["prev_month_return"] = prev_month_return
    out["reference_return"] = reference_return
    out["days_to_end"] = days_to_end.astype(float)
    out["is_first_session"] = is_first_session.astype(float)
    out["in_window"] = in_window.astype(float)
    return out


def generate_signals(df, d, r, h):
    ind = indicators(df, d, r, h)

    in_window = ind["in_window"].astype(bool).to_numpy()
    reference_return = ind["reference_return"].to_numpy()
    threshold = -r / 100.0

    raw_entry = in_window & (reference_return < threshold)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            window_just_ended = (not in_window[i]) and (i > 0 and in_window[i - 1])
            if bars_held >= h or window_just_ended:
                exits[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and raw_entry[i]:
            entries[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits