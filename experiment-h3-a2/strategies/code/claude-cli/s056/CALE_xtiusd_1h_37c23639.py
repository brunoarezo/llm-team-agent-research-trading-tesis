import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (12, 20, "int"),
    "umbral_debilidad": (0.0, 0.02, "float"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, hora_inicio, umbral_debilidad, hold_max):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    is_friday = pd.Series(dow == 4, index=idx)

    # Fecha calendario (para agrupar por día natural, no por sesión de trading)
    day_key = pd.Series(idx.date, index=idx)

    # Open de la primera barra de cada viernes (referencia del retorno intradía)
    friday_open = pd.Series(np.where(is_friday, df["open"].values, np.nan), index=idx)
    friday_first_open = friday_open.groupby(day_key).transform("first")

    # Retorno acumulado del viernes hasta la barra actual, respecto al open de apertura del viernes
    intraday_return = (df["close"] - friday_first_open) / friday_first_open

    # Umbral de precio: close <= open_apertura_viernes * (1 + umbral_debilidad)
    weakness_price_level = friday_first_open * (1.0 + umbral_debilidad)

    # Posición ordinal de la barra dentro del viernes (0 = primera barra del viernes)
    bar_in_friday = pd.Series(np.where(is_friday, 1, 0), index=idx).groupby(day_key).cumsum() - 1
    bar_in_friday = bar_in_friday.where(is_friday)

    # Hora >= hora_inicio, sobre barras cerradas
    hour_ok = pd.Series(hour >= hora_inicio, index=idx)

    out = pd.DataFrame(index=idx)
    out["is_friday"] = is_friday.astype(float)
    out["friday_first_open"] = friday_first_open
    out["intraday_return"] = intraday_return
    out["weakness_price_level"] = weakness_price_level
    out["bar_in_friday"] = bar_in_friday
    out["hour_ok"] = hour_ok.astype(float)
    out["day_key"] = pd.Series([str(d) for d in day_key], index=idx)
    return out


def generate_signals(df, hora_inicio, umbral_debilidad, hold_max):
    idx = df.index
    ind = indicators(df, hora_inicio, umbral_debilidad, hold_max)

    is_friday = ind["is_friday"] == 1.0
    hour_ok = ind["hour_ok"] == 1.0
    weak = df["close"] <= ind["weakness_price_level"]

    entry_candidate = (is_friday & hour_ok & weak).fillna(False)

    day_key = ind["day_key"]

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    # Recorremos por día natural para: (a) evitar reentradas el mismo viernes
    # una vez abierta la posición, (b) cerrar en la última barra del viernes
    # disponible o tras hold_max barras, lo que ocurra antes, y (c) no cruzar
    # nunca al fin de semana.
    in_position = False
    bars_held = 0
    n = len(idx)

    # Precalculamos, para cada barra viernes, si es la última barra del día
    # (comparando con la siguiente barra del mismo day_key).
    day_key_vals = day_key.values
    is_friday_vals = is_friday.values
    entry_candidate_vals = entry_candidate.values

    for i in range(n):
        if not is_friday_vals[i]:
            # Si por algún motivo veníamos en posición (no debería pasar
            # porque cerramos dentro del propio viernes), cerramos por seguridad.
            if in_position:
                exits.iloc[i - 1] = True if i > 0 else exits.iloc[i - 1]
                in_position = False
                bars_held = 0
            continue

        is_last_bar_of_friday = (i == n - 1) or (day_key_vals[i + 1] != day_key_vals[i])

        if in_position:
            bars_held += 1
            if is_last_bar_of_friday or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
            continue

        if entry_candidate_vals[i] and not is_last_bar_of_friday:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            # Si hold_max es 1 barra o coincide con la última barra del viernes,
            # se cerrará en la siguiente iteración del bucle correspondiente.

    return entries, exits