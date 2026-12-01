import pandas as pd
import numpy as np

PARAM_SPACE = {
    "theta": (0.5, 3.0, "float"),
    "j": (1, 10, "int"),
}


def _daily_keys(df):
    # Clave de jornada de broker: fecha normalizada del índice (no usa precios).
    return pd.Series(df.index.normalize(), index=df.index)


def indicators(df, theta, j):
    close = df["close"]
    hours = pd.Series(df.index.hour, index=df.index)
    day_key = _daily_keys(df)

    # --- sigma_fija: desvio de retornos log sobre ventana FIJA de 120 barras,
    # rezagada una barra extra para que en t solo se use informacion hasta t-1.
    log_ret = np.log(close / close.shift(1))
    sigma_t = log_ret.rolling(window=120, min_periods=120).std()
    sigma_lagged = sigma_t.shift(1)

    # --- ancla: media de los j cierres de la barra 22:00 (cierre real del
    # contado) de las jornadas de broker ANTERIORES ya cerradas.
    is_anchor_bar = hours == 22
    anchor_bar_close = close.where(is_anchor_bar)

    # Serie diaria: un valor por jornada (el cierre de su barra 22:00, o NaN
    # si esa jornada no tiene barra 22:00). Esto solo usa el calendario de
    # timestamps del propio dia (metadato), no precios futuros a otras
    # jornadas.
    daily_anchor_close = anchor_bar_close.groupby(day_key).max()
    daily_anchor_close = daily_anchor_close.sort_index()

    # Media movil de j jornadas CERRADAS, y luego se desplaza un dia entero
    # para que el valor asignado a la jornada d solo contenga informacion de
    # jornadas estrictamente anteriores a d (todas ya completas y conocidas
    # antes de que d comience). Asi nunca se usa el propio cierre 22:00 de la
    # jornada d (que recien ocurre al final de d) para operar dentro de d.
    daily_anchor_roll = daily_anchor_close.rolling(window=j, min_periods=j).mean()
    daily_anchor_roll_prev = daily_anchor_roll.shift(1)

    anchor = day_key.map(daily_anchor_roll_prev)

    discount = (anchor - close) / close

    out = pd.DataFrame(index=df.index)
    out["sigma"] = sigma_lagged
    out["anchor"] = anchor
    out["discount"] = discount
    out["hour"] = hours
    return out


def generate_signals(df, theta, j):
    ind = indicators(df, theta, j)
    hours = ind["hour"]
    day_key = _daily_keys(df)

    valid = ind["sigma"].notna() & ind["anchor"].notna()
    european_block = (hours >= 10) & (hours <= 15)

    raw_entry = european_block & valid & (ind["discount"] >= theta * ind["sigma"])
    raw_entry = raw_entry.fillna(False)

    # Como maximo una entrada por jornada de broker: solo el primer bar del
    # dia que cumple la condicion cuenta.
    entry_order = raw_entry.groupby(day_key).cumsum()
    entries = raw_entry & (entry_order == 1)

    # Salida: cierre de la barra 22:00 (cierre real del contado) del MISMO
    # dia. Si esa barra no existiera ese dia, se usa el cierre de la ultima
    # barra operable (hora != 0) de esa jornada. Esto se determina solo con
    # el calendario de timestamps de la propia jornada (metadato), no con
    # precios de otras jornadas ni de jornadas futuras.
    is_anchor_bar = hours == 22
    has_22_bar = pd.Series(is_anchor_bar, index=df.index).groupby(day_key).transform("any")

    nonzero_hour_mask = hours != 0
    hour_if_nonzero = hours.where(nonzero_hour_mask)
    max_nonzero_hour_of_day = hour_if_nonzero.groupby(day_key).transform("max")
    is_last_nonzero_bar = nonzero_hour_mask & (hours == max_nonzero_hour_of_day)

    exits = is_anchor_bar | (is_last_nonzero_bar & (~has_22_bar))
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits