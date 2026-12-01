import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bars_per_day": (2, 8, "int"),
    "atr_n": (5, 30, "int"),
    "ret_max_atr": (0.2, 2.5, "float"),
    "pct_cierre": (0.5, 0.95, "float"),
}


def _session_features(df, bars_per_day, atr_n):
    """Construye, de forma causal, la estructura de sesion diaria y el ATR
    diario a partir de barras de 4h, sin usar en ningun momento una barra
    futura respecto de la barra que se esta evaluando."""
    close = df["close"]

    # Clave de dia: fecha natural de cada barra. Es un dato propio de la
    # barra actual (su propio timestamp), no proviene de barras futuras.
    date_key = pd.Series(df.index.date, index=df.index)

    # Posicion de la barra dentro de su propio dia. cumcount solo cuenta
    # barras ya vistas (la actual y las pasadas) del mismo dia -> es
    # invariante a truncar el dataframe en cualquier punto posterior.
    bar_in_day = df.groupby(date_key).cumcount()

    # Se asume que la sesion japonesa queda representada por `bars_per_day`
    # barras de 4h (estructura de calendario, no un dato de precio futuro).
    # Con esto identificamos la barra que cierra la jornada (ultima
    # posicion) y la que reabre la siguiente (posicion 0), sin mirar nunca
    # si realmente llega o no una barra posterior.
    is_last_of_day = bar_in_day == (bars_per_day - 1)
    is_first_of_day = bar_in_day == 0

    # Rango de la jornada en curso calculado de forma EXPANDIDA dentro de
    # cada dia (cummax/cummin agrupados por dia): en la ultima barra del
    # dia coincide con el rango completo de la jornada; en barras
    # anteriores es solo el rango visto hasta ese instante. Nunca usa
    # barras futuras del mismo dia.
    day_high_exp = df.groupby(date_key)["high"].cummax()
    day_low_exp = df.groupby(date_key)["low"].cummin()
    day_range = day_high_exp - day_low_exp
    close_position_in_range = pd.Series(
        np.where(day_range > 0, (close - day_low_exp) / day_range, np.nan),
        index=df.index,
    )

    # Cierre de la sesion previa: se toma el cierre de la propia barra solo
    # en las barras que son "ultima del dia" (dato de la barra actual,
    # permitido). Luego se desplaza UNA posicion hacia atras (shift(1),
    # nunca shift(-n)) y se propaga hacia adelante con ffill, que solo
    # arrastra valores YA CONOCIDOS (pasados). El resultado en la barra t
    # es siempre el cierre de la ultima sesion ya completada ANTES de t,
    # nunca el de la sesion en curso.
    session_close = close.where(is_last_of_day)
    prior_session_close = session_close.shift(1).ffill()

    # ATR diario agregado por dia con groupby: cada fila agregada de un
    # dia D depende unicamente de las barras propias de ese dia D, por lo
    # que agregar por dia no mezcla informacion entre dias. Para evitar
    # que el dia D use su propio rango en el ATR que se le aplica, el ATR
    # diario se desplaza una posicion (shift(1), a nivel diario) antes de
    # proyectarlo sobre las barras de 4h: cada barra del dia D solo ve
    # informacion de dias estrictamente anteriores a D.
    daily = df.groupby(date_key).agg(
        high=("high", "max"), low=("low", "min"), close=("close", "last")
    )
    daily_prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - daily_prev_close).abs(),
            (daily["low"] - daily_prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_daily_lagged = atr_daily.shift(1)
    atr_daily_for_bar = date_key.map(atr_daily_lagged)

    day_return_price = close - prior_session_close

    return {
        "bar_in_day": bar_in_day,
        "is_last_of_day": is_last_of_day,
        "is_first_of_day": is_first_of_day,
        "close_position_in_range": close_position_in_range,
        "prior_session_close": prior_session_close,
        "atr_daily_for_bar": atr_daily_for_bar,
        "day_return_price": day_return_price,
    }


def indicators(df, bars_per_day, atr_n, ret_max_atr, pct_cierre):
    feat = _session_features(df, bars_per_day, atr_n)

    ret_threshold = ret_max_atr * feat["atr_daily_for_bar"]

    out = pd.DataFrame(index=df.index)
    out["bar_in_day"] = feat["bar_in_day"].astype(float)
    out["is_last_of_day"] = feat["is_last_of_day"].astype(float)
    out["is_first_of_day"] = feat["is_first_of_day"].astype(float)
    out["prior_session_close"] = feat["prior_session_close"]
    out["atr_daily_for_bar"] = feat["atr_daily_for_bar"]
    out["day_return_price"] = feat["day_return_price"]
    out["ret_threshold"] = ret_threshold
    out["close_position_in_range"] = feat["close_position_in_range"]
    return out


def generate_signals(df, bars_per_day, atr_n, ret_max_atr, pct_cierre):
    feat = _session_features(df, bars_per_day, atr_n)

    ret_threshold = ret_max_atr * feat["atr_daily_for_bar"]

    # (a) la jornada no cerro sobreextendida al alza: el retorno en precio
    #     de la sesion (cierre de hoy - cierre de la sesion previa) esta
    #     por debajo de ret_max_atr veces el ATR diario (ambos desplazados
    #     a informacion ya conocida antes del cierre de hoy salvo el
    #     propio cierre de hoy, que si es la barra actual).
    not_overextended = feat["day_return_price"] < ret_threshold

    # (b) el cierre de hoy no esta en el percentil superior del rango de
    #     la propia jornada (calculado de forma expandida, causal).
    not_near_top = feat["close_position_in_range"] < pct_cierre

    entries = feat["is_last_of_day"] & not_overextended & not_near_top
    exits = feat["is_first_of_day"]

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits