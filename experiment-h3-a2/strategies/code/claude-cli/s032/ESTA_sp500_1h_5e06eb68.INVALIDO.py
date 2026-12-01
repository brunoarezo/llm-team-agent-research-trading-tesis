import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_debilidad": (0.0, 2.0, "float"),
}


def indicators(df, n_vol, k_debilidad):
    close = df["close"]
    idx = df.index

    # Horas de apertura y cierre de la sesión de contado: son un hecho de
    # calendario (fijo por el propio esquema de barras del dataset), no una
    # estadística de precio sobre la serie futura.
    hours = idx.hour
    open_hour = hours.min()
    close_hour = hours.max()

    is_open_bar = hours == open_hour
    is_close_bar = hours == close_hour

    day_key = idx.normalize()

    # Valor de cierre de la barra de apertura de contado, propagado hacia
    # adelante (ffill, solo pasado->presente) dentro de cada día: en el
    # momento de cualquier barra posterior del mismo día ya se conoce.
    open_val = close.where(is_open_bar)
    day_open = open_val.groupby(day_key).ffill()

    # Retorno intradía desde la apertura de contado, causal en cada barra.
    ret_dia = close / day_open - 1.0

    # Serie diaria de ret_dia medida estrictamente en la barra de cierre.
    close_ret_by_day = ret_dia[is_close_bar].copy()
    close_ret_by_day.index = day_key[is_close_bar]

    # Volatilidad histórica: desviación típica de los n_vol días anteriores,
    # excluyendo el propio día (shift(1) hacia el pasado, no hacia el futuro).
    vol_by_day = close_ret_by_day.rolling(n_vol, min_periods=n_vol).std().shift(1)

    day_key_series = pd.Series(day_key, index=idx)
    vol = day_key_series.map(vol_by_day)

    threshold = -k_debilidad * vol

    out = pd.DataFrame(
        {
            "ret_dia": ret_dia,
            "vol": vol,
            "threshold": threshold,
        },
        index=idx,
    )
    return out


def generate_signals(df, n_vol, k_debilidad):
    ind = indicators(df, n_vol, k_debilidad)

    idx = df.index
    hours = idx.hour
    open_hour = hours.min()
    close_hour = hours.max()

    is_open_bar = pd.Series(hours == open_hour, index=idx)
    is_close_bar = pd.Series(hours == close_hour, index=idx)

    weak_session = ind["ret_dia"] < ind["threshold"]

    entries = (is_close_bar & weak_session).fillna(False)

    # Salida: al abrir la sesión de contado del siguiente día de mercado
    # presente en los datos. Al usar "la siguiente barra de apertura que
    # exista" en vez de una hora de reloj fija, la salida se ajusta sola a
    # festivos o cortes de sesión sin necesitar un parámetro de barras
    # máximas: siempre hay una próxima barra de apertura mientras haya datos.
    exits = is_open_bar.fillna(False)

    return entries.astype(bool), exits.astype(bool)